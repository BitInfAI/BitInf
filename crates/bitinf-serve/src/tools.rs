//! Tool-call, structured-output and MCP-facing helpers.
//!
//! Port slice of reference baseline `4f07a6b18`:
//!
//! * `terminal/serve/frontend.py` — [`ToolCall`], [`declared_type`] /
//!   [`coerce_value`], [`parse_tool_call`] (including the `recover` branches),
//!   the `_Lenient` reader behind [`lenient_json`] and [`cut_arguments`],
//!   [`tool_arguments`], [`json_tool_call`], and the structural walkers
//!   (`function_end` / `call_end` / `opener_at` / `param_end`).
//! * `terminal/serve/structured.py` — request preparation and structured
//!   answer validation are delegated to [`crate::template`] ([`prepare_format`],
//!   [`StructuredFormat`]); this module adds [`validate_structured_output`],
//!   [`parse_structured_output`] and the `structured_output_failed` envelope.
//! * `terminal/serve/mcp.py` — [`result_text`], the `max_result_chars` cap,
//!   `<server>__<tool>` naming/collision rules and the `error:` envelope.
//! * `terminal/serve/server_parts/core.py` — [`closest_declared`],
//!   [`dead_markup_tail`], [`markup_names`], [`rejected_tool_call_entry`].
//!
//! Everything here is synchronous and deterministic: no network, process,
//! filesystem or clock access. OpenAI/Anthropic conversions are pure data.
//! Tool-call ids produced by [`parse_output`] are `call_1`, `call_2`, … in
//! emission order instead of reference's random `call_<uuid>` so fixtures and
//! snapshots are reproducible.
//!
//! # Gaps
//!
//! * No streaming `OutputParser` state machine (`feed`/`finish`, `tool_start`,
//!   `tool_args`, reasoning/content channel splitting, `bare`/`json`/`invoke`
//!   streaming states, `ToolMarkupHold`, markup retry notes). [`parse_output`]
//!   reads the finished text as a whole.
//! * Only the template XML call form and the recovery spellings listed on
//!   [`parse_output`] are read from text; Hy4 tagged text is translated by
//!   [`parse_output_hy4`], Ling-32 by [`parse_output_ling32`], and Inkling-2 by
//!   [`parse_output_inkling`]. DSML and the JSON-dialect streaming parsers are
//!   not ported yet. A bare `<invoke>` or
//!   `<function_calls>` block outside `<tool_call>` stays text; a bare
//!   `<function=…>` line does recover.
//! * The JSON Schema validator is the same subset as `template.rs`
//!   (`type`, `enum`, `const`, `required`, `properties`,
//!   `additionalProperties`, `items`, string/number bounds, local `$ref`,
//!   `anyOf`/`oneOf`/`allOf`) plus `minItems`/`maxItems` for tool arguments.
//!   `pattern`, `format`, `multipleOf`, exclusive bounds, `uniqueItems`,
//!   tuple `items`, dependencies and remote refs are not checked. Duplicate
//!   JSON keys are not rejected (serde_json keeps the last one), and
//!   `integer` does not accept `1.0`.
//! * [`validate_structured_output`] delegates to `StructuredFormat::validate`,
//!   whose schema subset does not check `minItems`/`maxItems`; that mirrors
//!   the template slice. `finish_reason` must be exactly `stop`. Canonical
//!   structured JSON and generic MCP block JSON follow serde_json's sorted
//!   key order, not Python's insertion order.
//! * [`parse_output`] follows reference's server-side `stream_tools=True` view
//!   for an omitted `</tool_call>`: a complete function recovers on a natural
//!   stop. A bare `OutputParser(stream_tools=False)` leaves that wrapper as
//!   text even on `finish("stop")` (reference recorded at baseline).
//! * Loose envelope openers inside `<tool_call>` from `test_tool_call_envelope`
//!   (`<=NAME>`, `<function:NAME>`, `<function =NAME>`, bare `<NAME>`) are
//!   read after recovery normalization. Missing-angle-bracket openers remain
//!   text.
//! * Parameter-conversion uses `declared_type` only (top-level `type` or the
//!   union of `anyOf`/`oneOf` branches, `$ref` left unknown), like reference.
//! * MCP has a stdio client (`mcp.rs`) with initialize, paginated `tools/list`
//!   and `tools/call`; HTTP transport, retry/cancellation and image caching
//!   are pending. Handlers are injected closures; image/audio blocks are
//!   summarised as not shown, as
//!   `mcp.result_text` does.
//! * `parse_output` tracks fenced code blocks that start on their own line and
//!   single-backtick inline spans; double-backtick spans and indented code
//!   blocks are not tracked as code. Recovery of damaged parameter openers
//!   (`<=NAME>`, `<NAME>`) follows `parse_tool_call`, not every streaming
//!   branch of `OutputParser`.

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::template::{
    extract_json, prepare_format, python_json_dumps, repair_latex_escapes, StructuredFormat,
    TemplateError,
};

/// Event emitted by [`StreamingToolParser`] while the model's text arrives.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamingToolEvent {
    /// Plain answer text outside tool markup (never includes tool tags).
    Content(String),
    /// Reasoning text between `<think>` and `</think>`.
    Reasoning(String),
    /// A tool call started: its stable stream index and resolved name.
    ToolStart { index: usize, name: String },
    /// A fragment of the call's serialized JSON arguments object.
    ToolArgumentsDelta { index: usize, delta: String },
}

#[derive(Debug, Clone)]
struct StreamingCall {
    index: usize,
    definition: Option<ToolDefinition>,
    emitted_args: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StreamPhase {
    Text,
    Wrapper,
    FunctionBody,
    ParameterValue { name: String },
}

/// Byte offset just past the closing `}` of a JSON object at the start of
/// `text`, or `None` while the object is still incomplete.
fn json_object_end(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (index, byte) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if *byte == b'\\' {
                escaped = true;
            } else if *byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match *byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(index + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Incremental XML tool-markup parser used by the SSE dialect translators.
///
/// It follows the Qwen-style `<tool_call><function=NAME><parameter=P>value
/// </parameter>...</function></tool_call>` form (and bare `<function=...>`
/// when `recover` is set): content before/after markup is emitted as
/// [`StreamingToolEvent::Content`], a call starts at its function opener, and
/// each completed parameter emits a JSON object fragment
/// (`{"q":"x"}` -> `{"q":"x` + `}`). JSON `<tool_call>{...}</tool_call>`
/// bodies stay buffered and are left to the finished-text parser.
/// Auto-detect Hy4/Inkling output tags in a token stream and translate them
/// before the Qwen/JSON StreamingToolParser sees the text. Ling32 streaming is
/// handled by the final-output pass until its ambiguous `<tool_call>` prefix
/// is made distinguishable from the Qwen form.
enum StreamDialectMode {
    Detecting,
    Hy4(crate::hy4_dialect::Hy4Dialect),
    Ling32(crate::ling32_dialect::Ling32Dialect),
    Inkling(crate::inkling_dialect::InklingDialect),
}

struct StreamDialect {
    mode: StreamDialectMode,
    pending: String,
}

impl StreamDialect {
    fn new() -> Self {
        Self {
            mode: StreamDialectMode::Detecting,
            pending: String::new(),
        }
    }

    fn markers() -> &'static [&'static str] {
        &[
            "<think:opensource>",
            "</think:opensource>",
            "<tool_calls:opensource>",
            "</tool_calls:opensource>",
            "<tool_call:opensource>",
            "</tool_call:opensource>",
            "<arg_key:opensource>",
            "<arg_value:opensource>",
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_tool_error|>",
            "<|content_invoke_tool_json|>",
            "<|content_invoke_tool_text|>",
            "<|content_xml|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|endoftext|>",
        ]
    }

    fn feed(&mut self, text: &str, final_chunk: bool) -> String {
        self.pending.push_str(text);
        let mut out = String::new();
        loop {
            match &mut self.mode {
                StreamDialectMode::Hy4(dialect) => {
                    let chunk = std::mem::take(&mut self.pending);
                    out.push_str(&dialect.feed(&chunk, final_chunk));
                    break;
                }
                StreamDialectMode::Ling32(dialect) => {
                    let chunk = std::mem::take(&mut self.pending);
                    out.push_str(&dialect.feed(&chunk, final_chunk));
                    break;
                }
                StreamDialectMode::Inkling(dialect) => {
                    let chunk = std::mem::take(&mut self.pending);
                    out.push_str(&dialect.feed(&chunk, final_chunk));
                    break;
                }
                StreamDialectMode::Detecting => {}
            }
            let markers = Self::markers();
            let mut found: Option<(usize, &'static str)> = None;
            for &marker in markers {
                if let Some(index) = self.pending.find(marker) {
                    if found.is_none() || index < found.unwrap().0 {
                        found = Some((index, marker));
                    }
                }
            }
            if let Some(index) = self.pending.find("<tool_call>") {
                if found.is_none() || index < found.unwrap().0 {
                    found = Some((index, "<tool_call>"));
                }
            }
            if let Some((index, marker)) = found {
                if index > 0 {
                    out.push_str(&self.pending[..index]);
                    self.pending.drain(..index);
                }
                if marker == "<tool_call>" {
                    let after = &self.pending["<tool_call>".len()..];
                    let trimmed = after.trim_start();
                    if trimmed.is_empty() && !final_chunk {
                        break;
                    }
                    if trimmed.is_empty()
                        || trimmed.starts_with("<function=")
                        || trimmed.starts_with('{')
                        || trimmed.starts_with('<')
                    {
                        out.push_str("<tool_call>");
                        self.pending.drain(.."<tool_call>".len());
                        continue;
                    }
                    self.mode =
                        StreamDialectMode::Ling32(crate::ling32_dialect::Ling32Dialect::new());
                    continue;
                }
                self.mode = if marker.contains(":opensource>") {
                    StreamDialectMode::Hy4(crate::hy4_dialect::Hy4Dialect::new())
                } else {
                    StreamDialectMode::Inkling(crate::inkling_dialect::InklingDialect::new())
                };
                continue;
            }
            let mut hold = 0usize;
            for marker in markers
                .iter()
                .copied()
                .chain(std::iter::once("<tool_call>"))
            {
                let max = marker.len().saturating_sub(1).min(self.pending.len());
                for length in 1..=max {
                    if self.pending.is_char_boundary(self.pending.len() - length)
                        && marker.starts_with(&self.pending[self.pending.len() - length..])
                    {
                        hold = hold.max(length);
                        break;
                    }
                }
            }
            if final_chunk {
                hold = 0;
            }
            let emit_len = self.pending.len() - hold;
            if emit_len == 0 {
                break;
            }
            out.push_str(&self.pending[..emit_len]);
            self.pending.drain(..emit_len);
            break;
        }
        out
    }
}

pub struct StreamingToolParser {
    tools: Vec<ToolDefinition>,
    declared_only: bool,
    recover: bool,
    buffer: String,
    phase: StreamPhase,
    active: Option<StreamingCall>,
    in_wrapper: bool,
    started: usize,
    completed: usize,
    dialect: StreamDialect,
    in_think: bool,
}

impl StreamingToolParser {
    /// Create a parser for the given declared tools.
    pub fn new(tools: Vec<ToolDefinition>, declared_only: bool, recover: bool) -> Self {
        Self {
            tools,
            declared_only,
            recover,
            buffer: String::new(),
            phase: StreamPhase::Text,
            active: None,
            in_wrapper: false,
            started: 0,
            completed: 0,
            dialect: StreamDialect::new(),
            in_think: false,
        }
    }

    /// Number of tool calls whose start event was emitted.
    pub fn started_calls(&self) -> usize {
        self.started
    }

    /// Number of tool calls whose argument stream was closed.
    pub fn completed_calls(&self) -> usize {
        self.completed
    }

    /// Feed one text delta; returns zero or more incremental events.
    pub fn feed(&mut self, text: &str) -> Vec<StreamingToolEvent> {
        if !text.is_empty() {
            let translated = self.dialect.feed(text, false);
            self.buffer.push_str(&translated);
        }
        self.drive(false)
    }

    /// Flush at `Done`: emit any held plain text, close an open call's JSON.
    pub fn finish(&mut self) -> Vec<StreamingToolEvent> {
        let tail = self.dialect.feed("", true);
        self.buffer.push_str(&tail);
        let mut out = self.drive(true);
        if self.active.is_some() {
            self.close_active(&mut out);
        }
        self.buffer.clear();
        self.phase = StreamPhase::Text;
        out
    }

    fn drain(&mut self, len: usize) -> String {
        let taken: String = self.buffer[..len].to_owned();
        self.buffer.drain(..len);
        taken
    }

    fn skip_whitespace(&mut self) {
        let len = self
            .buffer
            .chars()
            .take_while(|ch| ch.is_whitespace())
            .map(char::len_utf8)
            .sum();
        if len > 0 {
            self.drain(len);
        }
    }

    fn start_function(&mut self, raw_name: &str, out: &mut Vec<StreamingToolEvent>) {
        let names = ToolNames::new(&self.tools, self.declared_only);
        let resolved = names.resolve(raw_name);
        let (name, definition) = match resolved {
            Some(definition) => (definition.name.clone(), Some(definition.clone())),
            None if !self.declared_only => (raw_name.to_string(), None),
            None => {
                self.active = None;
                return;
            }
        };
        let index = self.started;
        self.started += 1;
        self.active = Some(StreamingCall {
            index,
            definition,
            emitted_args: false,
        });
        out.push(StreamingToolEvent::ToolStart { index, name });
    }

    fn close_active(&mut self, out: &mut Vec<StreamingToolEvent>) {
        let Some(call) = self.active.take() else {
            return;
        };
        let delta = if call.emitted_args { "}" } else { "{}" };
        out.push(StreamingToolEvent::ToolArgumentsDelta {
            index: call.index,
            delta: delta.to_string(),
        });
        self.completed += 1;
    }

    fn emit_parameter(&mut self, name: &str, raw_value: &str, out: &mut Vec<StreamingToolEvent>) {
        let Some(call) = self.active.as_mut() else {
            return;
        };
        let declared = call
            .definition
            .as_ref()
            .and_then(|definition| definition.declared_type(name));
        let mut value = raw_value;
        if let Some(stripped) = value.strip_prefix('\n') {
            value = stripped;
        }
        if let Some(stripped) = value.strip_suffix('\n') {
            value = stripped;
        }
        let mut notes = Vec::new();
        let Some(coerced) = coerce_value(value, declared.as_deref(), &mut notes) else {
            return;
        };
        let mut delta = String::new();
        if !call.emitted_args {
            delta.push('{');
            call.emitted_args = true;
        } else {
            delta.push(',');
        }
        delta.push_str(&serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string()));
        delta.push(':');
        delta.push_str(&serde_json::to_string(&coerced).unwrap_or_else(|_| "null".to_string()));
        out.push(StreamingToolEvent::ToolArgumentsDelta {
            index: call.index,
            delta,
        });
    }

    fn drive(&mut self, finish: bool) -> Vec<StreamingToolEvent> {
        let mut out = Vec::new();
        loop {
            match self.phase.clone() {
                StreamPhase::Text => {
                    let mut earliest: Option<(usize, &'static str)> = None;
                    for (marker, active) in [
                        (TOOL_CALL_OPEN, true),
                        (FUNCTION_OPEN, self.recover),
                        ("<think>", true),
                        ("</think>", true),
                    ] {
                        if !active {
                            continue;
                        }
                        if let Some(position) = self.buffer.find(marker) {
                            earliest = Some(match earliest {
                                Some((current, current_marker)) if current <= position => {
                                    (current, current_marker)
                                }
                                _ => (position, marker),
                            });
                        }
                    }
                    let Some((position, marker)) = earliest else {
                        let mut hold = 0usize;
                        for (candidate, active) in [
                            (TOOL_CALL_OPEN, true),
                            (FUNCTION_OPEN, self.recover),
                            ("<think>", true),
                            ("</think>", true),
                        ] {
                            if !active {
                                continue;
                            }
                            let max = candidate.len().saturating_sub(1).min(self.buffer.len());
                            for length in 1..=max {
                                if self.buffer.is_char_boundary(self.buffer.len() - length)
                                    && candidate
                                        .starts_with(&self.buffer[self.buffer.len() - length..])
                                {
                                    hold = hold.max(length);
                                    break;
                                }
                            }
                        }
                        if finish {
                            hold = 0;
                        }
                        let emit_len = self.buffer.len() - hold;
                        if emit_len == 0 {
                            break;
                        }
                        let text = self.drain(emit_len);
                        if self.in_think {
                            out.push(StreamingToolEvent::Reasoning(text));
                        } else {
                            out.push(StreamingToolEvent::Content(text));
                        }
                        continue;
                    };
                    if position > 0 {
                        let text = self.drain(position);
                        if self.in_think {
                            out.push(StreamingToolEvent::Reasoning(text));
                        } else {
                            out.push(StreamingToolEvent::Content(text));
                        }
                        continue;
                    }
                    if marker == "<think>" {
                        self.drain("<think>".len());
                        self.in_think = true;
                        continue;
                    }
                    if marker == "</think>" {
                        self.drain("</think>".len());
                        self.in_think = false;
                        continue;
                    }
                    if marker == TOOL_CALL_OPEN {
                        self.drain(TOOL_CALL_OPEN.len());
                        self.in_wrapper = true;
                        self.phase = StreamPhase::Wrapper;
                        continue;
                    }
                    let Some(gt) = self.buffer.find('>') else {
                        break;
                    };
                    let name = self.buffer[FUNCTION_OPEN.len()..gt].trim().to_string();
                    self.drain(gt + 1);
                    self.in_wrapper = false;
                    self.start_function(&name, &mut out);
                    self.phase = StreamPhase::FunctionBody;
                }
                StreamPhase::Wrapper => {
                    self.skip_whitespace();
                    if self.buffer.starts_with(TOOL_CALL_CLOSE) {
                        self.drain(TOOL_CALL_CLOSE.len());
                        self.in_wrapper = false;
                        self.phase = StreamPhase::Text;
                        continue;
                    }
                    if self.buffer.starts_with(FUNCTION_OPEN) {
                        let Some(gt) = self.buffer.find('>') else {
                            break;
                        };
                        let name = self.buffer[FUNCTION_OPEN.len()..gt].trim().to_string();
                        self.drain(gt + 1);
                        self.start_function(&name, &mut out);
                        self.phase = StreamPhase::FunctionBody;
                        continue;
                    }
                    if self.buffer.starts_with('{') {
                        let Some(end) = json_object_end(&self.buffer) else {
                            break;
                        };
                        let json_text = self.drain(end);
                        if let Some(call) = json_tool_call(&json_text, &self.tools) {
                            let index = self.started;
                            self.started += 1;
                            out.push(StreamingToolEvent::ToolStart {
                                index,
                                name: call.name.clone(),
                            });
                            let arguments = serde_json::to_string(&Value::Object(call.arguments))
                                .unwrap_or_else(|_| "{}".to_string());
                            out.push(StreamingToolEvent::ToolArgumentsDelta {
                                index,
                                delta: arguments,
                            });
                            self.completed += 1;
                        }
                        // Stay in Wrapper so a following `</tool_call>` is
                        // consumed; a following JSON object can stream too.
                        continue;
                    }
                    if let Some(position) = self.buffer.find(TOOL_CALL_CLOSE) {
                        self.drain(position + TOOL_CALL_CLOSE.len());
                        self.in_wrapper = false;
                        self.phase = StreamPhase::Text;
                        continue;
                    }
                    if finish {
                        self.buffer.clear();
                        self.in_wrapper = false;
                        self.phase = StreamPhase::Text;
                    }
                    break;
                }
                StreamPhase::FunctionBody => {
                    self.skip_whitespace();
                    if self.buffer.starts_with(FUNCTION_CLOSE) {
                        self.drain(FUNCTION_CLOSE.len());
                        self.close_active(&mut out);
                        self.phase = if self.in_wrapper {
                            StreamPhase::Wrapper
                        } else {
                            StreamPhase::Text
                        };
                        continue;
                    }
                    if self.buffer.starts_with(TOOL_CALL_CLOSE) {
                        self.drain(TOOL_CALL_CLOSE.len());
                        self.close_active(&mut out);
                        self.in_wrapper = false;
                        self.phase = StreamPhase::Text;
                        continue;
                    }
                    if self.buffer.starts_with(PARAMETER_OPEN) {
                        let Some(gt) = self.buffer.find('>') else {
                            break;
                        };
                        let name = self.buffer[PARAMETER_OPEN.len()..gt].trim().to_string();
                        self.drain(gt + 1);
                        self.phase = StreamPhase::ParameterValue { name };
                        continue;
                    }
                    if let Some(position) = self.buffer.find('<') {
                        if position > 0 {
                            self.drain(position);
                            continue;
                        }
                    }
                    if finish {
                        self.buffer.clear();
                    }
                    break;
                }
                StreamPhase::ParameterValue { name } => {
                    let Some(position) = self.buffer.find(PARAMETER_CLOSE) else {
                        break;
                    };
                    let value = self.drain(position);
                    self.drain(PARAMETER_CLOSE.len());
                    self.emit_parameter(&name, &value, &mut out);
                    self.phase = StreamPhase::FunctionBody;
                }
            }
        }
        out
    }
}

/// `<tool_call>` wrapper opener (reference `CALL_START`).
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
/// `<tool_call>` wrapper closer (reference `CALL_END`).
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
/// `<function=…>` opener (reference `FUNC_START`).
pub const FUNCTION_OPEN: &str = "<function=";
/// `</function>` closer (reference `FUNC_END`).
pub const FUNCTION_CLOSE: &str = "</function>";
/// `<parameter=…>` opener (reference `PARAM_START`).
pub const PARAMETER_OPEN: &str = "<parameter=";
/// `</parameter>` closer (reference `PARAM_END`).
pub const PARAMETER_CLOSE: &str = "</parameter>";
/// `<arguments>` JSON-arguments recovery opener (reference `ARGS_START`).
pub const ARGUMENTS_OPEN: &str = "<arguments>";

/// Longest text `lenient_json` / `cut_arguments` reads (reference `LENIENT_MAX`).
pub const LENIENT_MAX: usize = 1 << 20;
/// Default MCP result cap (reference `DEFAULTS["max_result_chars"]`).
pub const DEFAULT_MAX_RESULT_CHARS: usize = 20_000;
/// Default MCP round cap (reference `DEFAULTS["max_rounds"]`).
pub const DEFAULT_MAX_ROUNDS: usize = 8;

/// Tool definition error or call/registry failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolError {
    /// A tool definition is malformed.
    InvalidDefinition(String),
    /// A tool call body does not read as a call.
    MalformedCall(String),
    /// A tool name is not registered.
    UnknownTool(String),
    /// Arguments do not satisfy the tool's JSON Schema.
    InvalidArguments(String),
    /// An injected handler failed.
    Handler(String),
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDefinition(message)
            | Self::MalformedCall(message)
            | Self::UnknownTool(message)
            | Self::InvalidArguments(message)
            | Self::Handler(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ToolError {}

/// A structured-output validation failure (reference `StructuredOutputError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredOutputError(pub String);

impl fmt::Display for StructuredOutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StructuredOutputError {}

fn default_parameters() -> Value {
    json!({"type": "object", "properties": {}})
}

/// A tool offered to the model.
///
/// `parameters` is always a JSON Schema object; an omitted schema becomes
/// `{"type":"object","properties":{}}` like reference's MCP hub.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Model-facing name (`server__tool` for MCP tools).
    pub name: String,
    /// Description shown to the model.
    #[serde(default)]
    pub description: String,
    /// JSON Schema of the arguments object.
    #[serde(default = "default_parameters")]
    pub parameters: Value,
    /// OpenAI strict-mode flag, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

impl ToolDefinition {
    /// Build a definition, rejecting an empty name or a non-object schema.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
    ) -> Result<Self, ToolError> {
        let name = name.into();
        if name.is_empty() {
            return Err(ToolError::InvalidDefinition(
                "tool name must be a non-empty string".to_string(),
            ));
        }
        let parameters = if parameters.is_null() {
            default_parameters()
        } else {
            parameters
        };
        if !parameters.is_object() {
            return Err(ToolError::InvalidDefinition(format!(
                "{name}: \"parameters\" must be an object (the JSON schema of its parameters)"
            )));
        }
        Ok(Self {
            name,
            description: description.into(),
            parameters,
            strict: None,
        })
    }

    /// Read the chat-template shape `{name, description, parameters}`.
    pub fn from_template(value: &Value) -> Result<Self, ToolError> {
        let object = value.as_object().ok_or_else(|| {
            ToolError::InvalidDefinition(
                "tool must be an object with a non-empty \"name\"".to_string(),
            )
        })?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                ToolError::InvalidDefinition(
                    "tool must be an object with a non-empty \"name\"".to_string(),
                )
            })?
            .to_string();
        let description = object
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let parameters = object.get("parameters").cloned().unwrap_or(Value::Null);
        let mut definition = Self::new(name, description, parameters)?;
        definition.strict = object.get("strict").and_then(Value::as_bool);
        Ok(definition)
    }

    /// Read the OpenAI Chat Completions or Responses shape:
    /// `{"type":"function","function":{"name",…}}` or
    /// `{"type":"function","name":…,"parameters":…}`.
    pub fn from_openai(value: &Value) -> Result<Self, ToolError> {
        let object = value.as_object().ok_or_else(|| {
            ToolError::InvalidDefinition(
                "tools must be a list of tool objects, each {\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}".to_string(),
            )
        })?;
        let wrapped = object.get("type").and_then(Value::as_str) == Some("function")
            && object.get("function").is_some_and(Value::is_object);
        let function = if wrapped {
            object.get("function").expect("checked above")
        } else {
            value
        };
        let function_object = function.as_object().ok_or_else(|| {
            ToolError::InvalidDefinition(
                "tool must be an object with a non-empty \"name\"".to_string(),
            )
        })?;
        let name = function_object
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                ToolError::InvalidDefinition(
                    "tool has no name: each tool must be {\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}".to_string(),
                )
            })?
            .to_string();
        let description = function_object
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let parameters = function_object
            .get("parameters")
            .cloned()
            .unwrap_or(Value::Null);
        let mut definition = Self::new(name, description, parameters)?;
        definition.strict = function_object.get("strict").and_then(Value::as_bool);
        Ok(definition)
    }

    /// Read the Anthropic Messages shape `{name, description, input_schema}`.
    pub fn from_anthropic(value: &Value) -> Result<Self, ToolError> {
        let object = value.as_object().ok_or_else(|| {
            ToolError::InvalidDefinition(
                "tools must be a list of tool objects, each {\"name\": ..., \"input_schema\": {...}}"
                    .to_string(),
            )
        })?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                ToolError::InvalidDefinition(
                    "tool has no name: each tool must be {\"name\": ..., \"input_schema\": {...}}"
                        .to_string(),
                )
            })?
            .to_string();
        let description = object
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let parameters = object.get("input_schema").cloned().unwrap_or(Value::Null);
        Self::new(name, description, parameters)
    }

    /// Build a model-facing definition from an MCP `tools/list` entry.
    pub fn from_mcp(model_name: impl Into<String>, tool: &Value) -> Result<Self, ToolError> {
        let object = tool.as_object().ok_or_else(|| {
            ToolError::InvalidDefinition("MCP tool must be an object".to_string())
        })?;
        let description = object
            .get("description")
            .and_then(Value::as_str)
            .or_else(|| object.get("title").and_then(Value::as_str))
            .unwrap_or("")
            .to_string();
        let mut parameters = object
            .get("inputSchema")
            .filter(|schema| schema.is_object())
            .cloned()
            .unwrap_or(Value::Null);
        if let Some(map) = parameters.as_object_mut() {
            if map.is_empty() {
                *map = default_parameters()
                    .as_object()
                    .cloned()
                    .unwrap_or_default();
            }
        }
        Self::new(model_name, description, parameters)
    }

    /// Chat-template shape `{name, description, parameters}`.
    pub fn to_template_value(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        })
    }

    /// OpenAI Chat Completions shape.
    pub fn to_openai_value(&self) -> Value {
        let mut function = Map::new();
        function.insert("name".to_string(), json!(self.name));
        if !self.description.is_empty() {
            function.insert("description".to_string(), json!(self.description));
        }
        function.insert("parameters".to_string(), self.parameters.clone());
        if let Some(strict) = self.strict {
            function.insert("strict".to_string(), json!(strict));
        }
        json!({"type": "function", "function": Value::Object(function)})
    }

    /// Anthropic Messages shape.
    pub fn to_anthropic_value(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        })
    }

    /// The declared parameter schemas, when the parameters schema has `properties`.
    pub fn properties(&self) -> Option<&Map<String, Value>> {
        self.parameters.get("properties").and_then(Value::as_object)
    }

    /// The parameter names this tool declares (empty when none).
    pub fn parameter_names(&self) -> HashSet<String> {
        self.properties()
            .map(|properties| properties.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// The parameter's declared JSON type(s), as reference's `declared_type`.
    pub fn declared_type(&self, parameter: &str) -> Option<Vec<String>> {
        self.properties()
            .and_then(|properties| properties.get(parameter))
            .and_then(declared_type)
    }
}

/// Parse an OpenAI `tools` list into definitions. Missing/null/empty becomes
/// no tools; anything else must be a list of tool objects with a non-empty
/// name and an object `parameters` schema. A JSON string holding the list is
/// decoded once (reference `_object_list`).
pub fn tools_from_openai(value: Option<&Value>) -> Result<Vec<ToolDefinition>, ToolError> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    if let Value::Array(items) = value {
        if items.is_empty() {
            return Ok(Vec::new());
        }
    }
    let decode = |text: &str| -> Result<Value, ToolError> {
        serde_json::from_str::<Value>(text).map_err(|_| {
            ToolError::InvalidDefinition(
                "tools must be a list of objects (a string was sent that is not JSON)".to_string(),
            )
        })
    };
    let value = match value {
        Value::String(text) => decode(text)?,
        other => other.clone(),
    };
    let Some(items) = value.as_array() else {
        return Err(ToolError::InvalidDefinition(
            "tools must be a list of tool objects, each {\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}".to_string(),
        ));
    };
    let mut tools = Vec::with_capacity(items.len());
    for item in items {
        tools.push(
            ToolDefinition::from_openai(item).map_err(|error| match error {
                ToolError::InvalidDefinition(message) if message.starts_with("tool has no name") => {
                    ToolError::InvalidDefinition(
                        "tools must be a list of tool objects, each {\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}".to_string(),
                    )
                }
                other => other,
            })?,
        );
    }
    Ok(tools)
}

/// One tool call: the model-facing name, JSON arguments and optional id.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Call id; [`parse_output`] assigns deterministic `call_<n>` ids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Tool name (the declared spelling when an alias was resolved).
    pub name: String,
    /// Arguments mapping.
    #[serde(default)]
    pub arguments: Map<String, Value>,
}

impl ToolCall {
    /// A call without an id.
    pub fn new(name: impl Into<String>, arguments: Map<String, Value>) -> Self {
        Self {
            id: None,
            name: name.into(),
            arguments,
        }
    }

    /// Attach an id.
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// OpenAI tool-call object; `id` falls back to `call_0` when unset.
    pub fn to_openai_value(&self) -> Value {
        json!({
            "id": self.id.clone().unwrap_or_else(|| "call_0".to_string()),
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": serde_json::to_string(&self.arguments).unwrap_or_else(|_| "{}".to_string()),
            }
        })
    }
}

/// Result of running one tool.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolResult {
    /// Id of the call this answers.
    pub call_id: Option<String>,
    /// Routed tool name.
    pub name: String,
    /// Text the model reads (already capped when built by the registry).
    pub content: String,
    /// `structuredContent` from an MCP result, when present.
    pub structured_content: Option<Value>,
    /// Cached raster image entries from an MCP result (when
    /// `BITINF_MCP_MEDIA_DIR` is configured).
    pub images: Vec<Value>,
    /// Whether the tool reported an error (`isError` or a routing failure).
    pub is_error: bool,
    /// Whether `content` was cut at `max_result_chars`.
    pub truncated: bool,
    /// Full character length before truncation.
    pub full_chars: usize,
}

impl ToolResult {
    /// A successful plain-text result.
    pub fn text(
        call_id: Option<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        let content = content.into();
        let full_chars = content.chars().count();
        Self {
            call_id,
            name: name.into(),
            content,
            structured_content: None,
            images: Vec::new(),
            is_error: false,
            truncated: false,
            full_chars,
        }
    }

    /// A failure result whose text starts with `error: `.
    pub fn error(
        call_id: Option<String>,
        name: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        let message = message.into();
        let content = format!("error: {message}");
        Self {
            is_error: true,
            full_chars: content.chars().count(),
            content,
            call_id,
            name: name.into(),
            structured_content: None,
            images: Vec::new(),
            truncated: false,
        }
    }

    /// Build a result from an MCP `tools/call` result object (content blocks,
    /// `structuredContent`, `isError`), capped at `max_chars` (0 = no cap).
    pub fn from_mcp_result(
        call_id: Option<String>,
        name: impl Into<String>,
        result: &Value,
        max_chars: usize,
    ) -> Self {
        let mut text = result_text(result);
        let is_error = result.get("isError").and_then(Value::as_bool) == Some(true);
        if is_error {
            let message = if text.is_empty() {
                "the tool reported an error".to_string()
            } else {
                text
            };
            text = format!("error: {message}");
        }
        let full = text.chars().count();
        let (content, truncated) = cap_text(&text, max_chars);
        let images = std::env::var("BITINF_MCP_MEDIA_DIR")
            .ok()
            .filter(|dir| !dir.trim().is_empty())
            .and_then(|dir| crate::mcp::cache_images(result, std::path::Path::new(&dir)).ok())
            .unwrap_or_default();
        Self {
            call_id,
            name: name.into(),
            full_chars: full,
            content,
            structured_content: result.get("structuredContent").cloned(),
            images,
            is_error,
            truncated,
        }
    }

    /// Model-facing tool content when cached MCP images exist: a text block
    /// with the "not shown" note changed to "image attached", followed by image
    /// source paths under `BITINF_MCP_MEDIA_DIR`. `None` without images or when
    /// the media directory is not configured.
    pub fn model_content(&self) -> Option<Vec<Value>> {
        let directory = std::env::var("BITINF_MCP_MEDIA_DIR").ok()?;
        self.model_content_in(std::path::Path::new(&directory))
    }

    fn model_content_in(&self, directory: &std::path::Path) -> Option<Vec<Value>> {
        if self.images.is_empty() {
            return None;
        }
        let mut content = vec![json!({
            "type": "text",
            "text": self.content.replace("not shown to the model]", "image attached]"),
        })];
        for image in &self.images {
            let url = image.get("url").and_then(Value::as_str)?;
            let name = url.strip_prefix("tool-media/")?;
            content.push(json!({
                "type": "image",
                "source": directory.join(name).to_string_lossy(),
            }));
        }
        Some(content)
    }

    /// Template tool message (`{"role":"tool","tool_call_id":…,"content":…}`).
    pub fn to_tool_message(&self) -> Value {
        json!({
            "role": "tool",
            "tool_call_id": self.call_id.clone().unwrap_or_default(),
            "content": self.content,
        })
    }
}

fn thousands(number: usize) -> String {
    let digits = number.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Cap text like `McpHub.call`: a positive cap slices at the cap and appends
/// reference's truncation note with the full and kept character counts.
pub fn cap_text(text: &str, max_chars: usize) -> (String, bool) {
    let full = text.chars().count();
    if max_chars == 0 || full <= max_chars {
        return (text.to_string(), false);
    }
    let kept: String = text.chars().take(max_chars).collect();
    (
        format!(
            "{kept}\n\n[... truncated: the tool returned {} characters; only the first {} are shown]",
            thousands(full),
            thousands(max_chars)
        ),
        true,
    )
}

/// Port of reference `mcp.result_text`: MCP content blocks as the model reads
/// them, other blocks named; `structuredContent` when there are no blocks.
pub fn result_text(result: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(blocks) = result.get("content").and_then(Value::as_array) {
        for block in blocks {
            let Some(object) = block.as_object() else {
                continue;
            };
            let kind = object.get("type").and_then(Value::as_str).unwrap_or("");
            match kind {
                "text" => {
                    let text = object
                        .get("text")
                        .map(value_to_python_string)
                        .unwrap_or_default();
                    parts.push(text);
                }
                "resource" => {
                    let resource = object.get("resource").and_then(Value::as_object);
                    if let Some(text) = resource.and_then(|r| r.get("text")) {
                        parts.push(value_to_python_string(text));
                    } else if let Some(resource) = resource {
                        let uri = resource
                            .get("uri")
                            .map(value_to_python_string)
                            .unwrap_or_default();
                        let mime = resource
                            .get("mimeType")
                            .map(value_to_python_string)
                            .unwrap_or_else(|| "binary".to_string());
                        parts.push(format!("[resource {uri} ({mime}), not shown]"));
                    }
                }
                "resource_link" => {
                    let name = object
                        .get("name")
                        .map(value_to_python_string)
                        .unwrap_or_default();
                    let uri = object
                        .get("uri")
                        .map(value_to_python_string)
                        .unwrap_or_default();
                    parts.push(format!("[resource link: {name} {uri}]").replace("  ", " "));
                }
                "image" | "audio" => {
                    let data_len = object
                        .get("data")
                        .map(value_to_python_string)
                        .map(|data| data.chars().count())
                        .unwrap_or(0);
                    let size = data_len * 3 / 4;
                    let mime = object
                        .get("mimeType")
                        .map(value_to_python_string)
                        .unwrap_or_else(|| "?".to_string());
                    parts.push(format!(
                        "[{kind} ({mime}, {} bytes): not shown to the model]",
                        thousands(size)
                    ));
                }
                _ => parts.push(python_json_dumps(block)),
            }
        }
    }
    if parts.is_empty() {
        if let Some(structured) = result.get("structuredContent") {
            if !structured.is_null() {
                parts.push(python_json_dumps(structured));
            }
        }
    }
    parts.join("\n")
}

fn value_to_python_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        other => py_repr(other),
    }
}

fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'")),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(py_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, value)| format!("'{}': {}", key.replace('\'', "\\'"), py_repr(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Number(number) => number.to_string(),
    }
}

/// reference's `structured_output_failed` HTTP 502 error body.
pub fn structured_output_error_envelope(message: &str) -> Value {
    json!({
        "error": {
            "type": "structured_output_failed",
            "code": "structured_output_failed",
            "message": message,
        }
    })
}

/// Generic error envelope `{"error":{"type",("code",)"message"}}`.
pub fn error_envelope(kind: &str, code: Option<&str>, message: &str) -> Value {
    let mut error = Map::new();
    error.insert("type".to_string(), json!(kind));
    if let Some(code) = code {
        error.insert("code".to_string(), json!(code));
    }
    error.insert("message".to_string(), json!(message));
    json!({ "error": Value::Object(error) })
}

/// Response-format preparation, delegated to the template slice's
/// `prepare_format` (injects the output directive and checks the object root
/// and local references).
pub fn prepare_structured_format(
    response_format: Option<&Value>,
    messages: &[Value],
    with_tools: bool,
) -> Result<(Vec<Value>, Option<StructuredFormat>), TemplateError> {
    prepare_format(response_format, messages, with_tools)
}

/// Validate a finished structured answer like reference's `validated_json`:
/// only `finish_reason == "stop"` is accepted, the JSON is extracted with
/// [`extract_json`], optional LaTeX escape repair is retried only after the
/// strict parse failed, and the template validator's subset is applied.
/// Returns reference's compact canonical JSON.
pub fn validate_structured_output(
    format: &StructuredFormat,
    text: &str,
    finish_reason: &str,
) -> Result<String, StructuredOutputError> {
    if finish_reason != "stop" {
        return Err(StructuredOutputError(format!(
            "structured output was incomplete (finish_reason={finish_reason}); increase the output budget"
        )));
    }
    format
        .validated_json(text)
        .map_err(|error| StructuredOutputError(error.message().to_string()))
}

/// [`validate_structured_output`] returning the parsed JSON value.
pub fn parse_structured_output(
    format: &StructuredFormat,
    text: &str,
    finish_reason: &str,
) -> Result<Value, StructuredOutputError> {
    let canonical = validate_structured_output(format, text, finish_reason)?;
    serde_json::from_str(&canonical)
        .map_err(|error| StructuredOutputError(format!("structured output is not JSON: {error}")))
}

/// Validate a structured answer through the template slice's validator for a
/// raw schema + repair flag (the dialect route's `StructuredFormat` carries
/// those two fields). Returns reference's compact canonical JSON.
pub fn validate_output_format(
    schema: &Value,
    repair_latex_escapes: bool,
    text: &str,
    finish_reason: &str,
) -> Result<String, StructuredOutputError> {
    let format = StructuredFormat {
        kind: crate::template::StructuredFormatKind::JsonSchema {
            name: "response".to_string(),
            strict: None,
        },
        schema: schema.clone(),
        repair_latex_escapes,
    };
    validate_structured_output(&format, text, finish_reason)
}

/// Repair the backslashes that are not valid JSON escapes (reference
/// `structured.repair_latex_escapes`, re-exported for tool-call callers).
pub fn repair_escapes(text: &str) -> String {
    repair_latex_escapes(text)
}

/// First JSON object in prose (reference `structured.extract_json`).
pub fn first_json_object(text: &str) -> String {
    extract_json(text)
}

// ------------------------------------------------------------------------------------------------ schema validation

fn json_type_matches(value: &Value, schema_type: &str) -> bool {
    match schema_type {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        _ => false,
    }
}

fn resolve_local_ref<'a>(schema: &'a Value, root: &'a Value) -> Result<Option<&'a Value>, String> {
    let Some(reference) = schema.get("$ref").and_then(Value::as_str) else {
        return Ok(None);
    };
    if !reference.starts_with('#') {
        return Err(format!(
            "remote schema reference {reference:?} is not supported"
        ));
    }
    let mut target = root;
    for part in reference[1..].split('/').skip(1) {
        let part = part.replace("~1", "/").replace("~0", "~");
        target = target
            .get(&part)
            .ok_or_else(|| format!("schema reference {reference:?} does not resolve"))?;
    }
    Ok(Some(target))
}

fn validate_schema_at(
    value: &Value,
    schema: &Value,
    root: &Value,
    path: &str,
    refs: &mut Vec<String>,
) -> Result<(), String> {
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        if refs.iter().any(|seen| seen == reference) {
            return Err(format!("schema reference cycle at {reference:?}"));
        }
        if let Some(target) = resolve_local_ref(schema, root)? {
            refs.push(reference.to_string());
            let result = validate_schema_at(value, target, root, path, refs);
            refs.pop();
            return result;
        }
    }
    if let Some(schema_type) = schema.get("type") {
        let matches = match schema_type {
            Value::String(kind) => json_type_matches(value, kind),
            Value::Array(kinds) => kinds
                .iter()
                .filter_map(Value::as_str)
                .any(|kind| json_type_matches(value, kind)),
            Value::Null => true,
            _ => true,
        };
        if !matches {
            return Err(format!(
                "model output failed the JSON Schema at {path}: value is not of type {schema_type}"
            ));
        }
    }
    if let Some(constant) = schema.get("const") {
        if value != constant {
            return Err(format!(
                "model output failed the JSON Schema at {path}: value does not match const"
            ));
        }
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        if !values.iter().any(|allowed| allowed == value) {
            return Err(format!(
                "model output failed the JSON Schema at {path}: value is not one of the allowed values"
            ));
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = schema.get(key).and_then(Value::as_array) {
            let mut matches = 0;
            for branch in branches {
                if validate_schema_at(value, branch, root, path, refs).is_ok() {
                    matches += 1;
                }
            }
            if (key == "anyOf" && matches == 0) || (key == "oneOf" && matches != 1) {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: value failed {key}"
                ));
            }
        }
    }
    if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            validate_schema_at(value, branch, root, path, refs)?;
        }
    }
    if let Some(object) = value.as_object() {
        if let Some(minimum) = schema.get("minProperties").and_then(Value::as_u64) {
            if object.len() < minimum as usize {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: object has fewer than {minimum} properties"
                ));
            }
        }
        if let Some(maximum) = schema.get("maxProperties").and_then(Value::as_u64) {
            if object.len() > maximum as usize {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: object has more than {maximum} properties"
                ));
            }
        }
        if let Some(required) = schema.get("required").and_then(Value::as_array) {
            for key in required.iter().filter_map(Value::as_str) {
                if !object.contains_key(key) {
                    return Err(format!(
                        "model output failed the JSON Schema at {path}: missing required property {key:?}"
                    ));
                }
            }
        }
        let properties = schema.get("properties").and_then(Value::as_object);
        for (key, child) in object {
            let child_path = if path == "/" {
                format!("/{key}")
            } else {
                format!("{path}/{key}")
            };
            if let Some(property_schema) = properties.and_then(|map| map.get(key)) {
                validate_schema_at(child, property_schema, root, &child_path, refs)?;
            } else if let Some(additional) = schema.get("additionalProperties") {
                match additional {
                    Value::Bool(false) => {
                        return Err(format!(
                            "model output failed the JSON Schema at {child_path}: additional property {key:?} is not allowed"
                        ));
                    }
                    Value::Object(_) => {
                        validate_schema_at(child, additional, root, &child_path, refs)?
                    }
                    _ => {}
                }
            }
        }
        if let Some(property_names) = schema.get("propertyNames") {
            for key in object.keys() {
                let child_path = if path == "/" {
                    format!("/{key}")
                } else {
                    format!("{path}/{key}")
                };
                validate_schema_at(
                    &Value::String(key.clone()),
                    property_names,
                    root,
                    &child_path,
                    refs,
                )?;
            }
        }
        if let Some(dependencies) = schema.get("dependentRequired").and_then(Value::as_object) {
            for (trigger, dependency) in dependencies {
                if !object.contains_key(trigger) {
                    continue;
                }
                if let Some(required) = dependency.as_array() {
                    for key in required.iter().filter_map(Value::as_str) {
                        if !object.contains_key(key) {
                            return Err(format!(
                                "model output failed the JSON Schema at {path}: property {trigger:?} requires {key:?}"
                            ));
                        }
                    }
                }
            }
        }
        if let Some(dependencies) = schema.get("dependentSchemas").and_then(Value::as_object) {
            for (trigger, dependency) in dependencies {
                if object.contains_key(trigger) {
                    validate_schema_at(value, dependency, root, path, refs)?;
                }
            }
        }
        if let Some(dependencies) = schema.get("dependencies").and_then(Value::as_object) {
            for (trigger, dependency) in dependencies {
                if !object.contains_key(trigger) {
                    continue;
                }
                match dependency {
                    Value::Array(required) => {
                        for key in required.iter().filter_map(Value::as_str) {
                            if !object.contains_key(key) {
                                return Err(format!(
                                    "model output failed the JSON Schema at {path}: property {trigger:?} requires {key:?}"
                                ));
                            }
                        }
                    }
                    Value::Object(_) => validate_schema_at(value, dependency, root, path, refs)?,
                    _ => {}
                }
            }
        }
    }
    if let Some(items) = value.as_array() {
        match schema.get("items") {
            Some(Value::Array(tuple)) => {
                for (index, item) in items.iter().enumerate() {
                    let item_path = format!("{path}/{index}");
                    if let Some(item_schema) = tuple.get(index) {
                        validate_schema_at(item, item_schema, root, &item_path, refs)?;
                    } else if let Some(additional) = schema.get("additionalItems") {
                        match additional {
                            Value::Bool(false) => {
                                return Err(format!(
                                    "model output failed the JSON Schema at {item_path}: additional array item is not allowed"
                                ));
                            }
                            Value::Object(_) => {
                                validate_schema_at(item, additional, root, &item_path, refs)?
                            }
                            _ => {}
                        }
                    }
                }
            }
            Some(items_schema) => {
                for (index, item) in items.iter().enumerate() {
                    validate_schema_at(item, items_schema, root, &format!("{path}/{index}"), refs)?;
                }
            }
            None => {}
        }
        if let Some(minimum) = schema.get("minItems").and_then(Value::as_u64) {
            if items.len() < minimum as usize {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: array has fewer than {minimum} items"
                ));
            }
        }
        if let Some(maximum) = schema.get("maxItems").and_then(Value::as_u64) {
            if items.len() > maximum as usize {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: array has more than {maximum} items"
                ));
            }
        }
        if schema.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
            let mut seen = std::collections::HashSet::new();
            for item in items {
                if !seen.insert(serde_json::to_string(item).unwrap_or_default()) {
                    return Err(format!(
                        "model output failed the JSON Schema at {path}: array items are not unique"
                    ));
                }
            }
        }
    }
    if let Some(text) = value.as_str() {
        let length = text.chars().count() as u64;
        if let Some(minimum) = schema.get("minLength").and_then(Value::as_u64) {
            if length < minimum {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: string is shorter than {minimum}"
                ));
            }
        }
        if let Some(maximum) = schema.get("maxLength").and_then(Value::as_u64) {
            if length > maximum {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: string is longer than {maximum}"
                ));
            }
        }
        if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
            let regex = regex::Regex::new(pattern).map_err(|error| {
                format!(
                    "model output failed the JSON Schema at {path}: invalid string pattern {pattern:?}: {error}"
                )
            })?;
            if !regex.is_match(text) {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: string does not match pattern {pattern:?}"
                ));
            }
        }
        if let Some(format) = schema.get("format").and_then(Value::as_str) {
            if let Err(message) = crate::template::validate_json_format(format, text) {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: {message}"
                ));
            }
        }
    }
    if let Some(number) = value.as_f64() {
        if let Some(minimum) = schema.get("minimum").and_then(Value::as_f64) {
            if number < minimum {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: number is below minimum {minimum}"
                ));
            }
        }
        if let Some(maximum) = schema.get("maximum").and_then(Value::as_f64) {
            if number > maximum {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: number is above maximum {maximum}"
                ));
            }
        }
        if let Some(minimum) = schema.get("exclusiveMinimum").and_then(Value::as_f64) {
            if number <= minimum {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: number is not above exclusiveMinimum {minimum}"
                ));
            }
        }
        if let Some(maximum) = schema.get("exclusiveMaximum").and_then(Value::as_f64) {
            if number >= maximum {
                return Err(format!(
                    "model output failed the JSON Schema at {path}: number is not below exclusiveMaximum {maximum}"
                ));
            }
        }
        if let Some(multiple) = schema.get("multipleOf").and_then(Value::as_f64) {
            if multiple > 0.0 {
                let quotient = number / multiple;
                if (quotient - quotient.round()).abs() > 1e-9 * quotient.abs().max(1.0) {
                    return Err(format!(
                        "model output failed the JSON Schema at {path}: number is not a multiple of {multiple}"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Validate a JSON value against the supported JSON Schema subset. Error
/// messages follow the template slice's wording and include the JSON path.
/// This validator is aligned with `template.rs::validate_schema`; the only
/// extra keywords are `minItems` and `maxItems`.
pub fn validate_json_schema(value: &Value, schema: &Value) -> Result<(), String> {
    validate_schema_at(value, schema, schema, "/", &mut Vec::new())
}

/// Validate tool-call arguments against a tool's `parameters` schema.
pub fn validate_arguments(
    definition: &ToolDefinition,
    arguments: &Map<String, Value>,
) -> Result<(), ToolError> {
    validate_json_schema(&Value::Object(arguments.clone()), &definition.parameters)
        .map_err(ToolError::InvalidArguments)
}

// ------------------------------------------------------------------------------------------------ argument coercion

/// reference's `declared_type`: the parameter's declared JSON type(s) — its
/// top-level `type`, else the union of its `anyOf`/`oneOf` branches (nested
/// branches included). `None` when no branch names a type (a `$ref`, an open
/// schema), in which case values are read as with no schema.
pub fn declared_type(prop: &Value) -> Option<Vec<String>> {
    fn inner(prop: &Value, depth: usize) -> Option<Vec<String>> {
        if !prop.is_object() || depth > 8 {
            return None;
        }
        if let Some(kind) = prop.get("type") {
            if !kind.is_null() {
                return match kind {
                    Value::String(text) => Some(vec![text.clone()]),
                    Value::Array(items) => Some(
                        items
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect(),
                    ),
                    _ => None,
                };
            }
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(branches) = prop.get(key).and_then(Value::as_array) {
                if branches.is_empty() {
                    continue;
                }
                let mut out: Vec<String> = Vec::new();
                for branch in branches {
                    let types = inner(branch, depth + 1)?;
                    for kind in types {
                        if !out.contains(&kind) {
                            out.push(kind);
                        }
                    }
                }
                return Some(out);
            }
        }
        None
    }
    inner(prop, 0)
}

fn declares(declared: Option<&[String]>, kind: &str) -> bool {
    declared.is_some_and(|types| types.iter().any(|candidate| candidate == kind))
}

fn is_integer_text(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut index = 0;
    if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
        index += 1;
    }
    if index >= bytes.len() {
        return false;
    }
    bytes[index..].iter().all(u8::is_ascii_digit)
}

fn is_number_text(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut index = 0;
    if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
        index += 1;
    }
    let start_digits = index;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        index += 1;
    }
    let int_digits = index - start_digits;
    let mut frac_digits = 0;
    if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        let start = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        frac_digits = index - start;
    }
    if int_digits == 0 && frac_digits == 0 {
        return false;
    }
    if index < bytes.len() && (bytes[index] == b'e' || bytes[index] == b'E') {
        index += 1;
        if index < bytes.len() && (bytes[index] == b'+' || bytes[index] == b'-') {
            index += 1;
        }
        let start = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index == start {
            return false;
        }
    }
    index == bytes.len()
}

/// Port of reference `coerce_value`: a non-string parameter's text becomes its
/// declared value. Returns `None` when the parameter must be left out
/// (reference's `_SKIP`: an empty/`null`/`None` value for a non-nullable,
/// non-string parameter).
pub fn coerce_value(
    value: &str,
    declared: Option<&[String]>,
    notes: &mut Vec<String>,
) -> Option<Value> {
    fn inner(
        value: &str,
        declared: Option<&[String]>,
        notes: &mut Vec<String>,
        depth: usize,
    ) -> Option<Value> {
        if depth > 32 {
            return Some(Value::String(value.to_string()));
        }
        if declared == Some(&["string".to_string()]) {
            return Some(Value::String(value.to_string()));
        }
        let boolean = declared.is_some_and(|types| {
            (types.iter().any(|kind| kind == "boolean")
                && !types.iter().any(|kind| kind == "string"))
                || types == ["boolean".to_string()]
        });
        if boolean {
            let lowered = value.trim().to_ascii_lowercase();
            if lowered == "true" || lowered == "false" {
                return Some(Value::Bool(lowered == "true"));
            }
        }
        let s = value.trim();
        if declared.is_some()
            && !declares(declared, "string")
            && (s.is_empty() || s.eq_ignore_ascii_case("null") || s.eq_ignore_ascii_case("none"))
        {
            return if declares(declared, "null") {
                Some(Value::Null)
            } else {
                None
            };
        }
        match serde_json::from_str::<Value>(value) {
            Ok(parsed) => {
                if let Value::String(text) = &parsed {
                    if (declares(declared, "array") || declares(declared, "object"))
                        && (text.trim_start().starts_with('[')
                            || text.trim_start().starts_with('{'))
                    {
                        if let Ok(inner_value) = serde_json::from_str::<Value>(text) {
                            return Some(inner_value);
                        }
                        return inner(text, declared, notes, depth + 1);
                    }
                }
                Some(parsed)
            }
            Err(_) => {
                if !declares(declared, "string") {
                    if declares(declared, "integer") && is_integer_text(s) {
                        if let Ok(integer) = s.parse::<i64>() {
                            return Some(json!(integer));
                        }
                    }
                    if declares(declared, "number") && is_number_text(s) {
                        if let Ok(number) = s.parse::<f64>() {
                            if number.is_finite() {
                                return Some(json!(number));
                            }
                        }
                    }
                }
                let trimmed_start = value.trim_start();
                if !(trimmed_start.starts_with('[')
                    || trimmed_start.starts_with('{')
                    || trimmed_start.starts_with('`'))
                    || declares(declared, "string")
                {
                    return Some(Value::String(value.to_string()));
                }
                match lenient_json(value) {
                    Ok(parsed) => {
                        notes.push(format!(
                            "a damaged JSON {} argument was read as written",
                            if parsed.is_array() { "array" } else { "object" }
                        ));
                        Some(parsed)
                    }
                    Err(_) => Some(Value::String(value.to_string())),
                }
            }
        }
    }
    inner(value, declared, notes, 0)
}

// ------------------------------------------------------------------------------------------------ lenient JSON

fn strip_json_fence(body: &str) -> Option<&str> {
    let rest = body.strip_prefix("```")?;
    let bytes = rest.as_bytes();
    let mut index = 0;
    while index < bytes.len() && (bytes[index] == b' ' || bytes[index] == b'\t') {
        index += 1;
    }
    if rest[index..].len() >= 4 && rest[index..index + 4].eq_ignore_ascii_case("json") {
        index += 4;
    }
    while index < bytes.len() && (bytes[index] == b' ' || bytes[index] == b'\t') {
        index += 1;
    }
    if index < bytes.len() && bytes[index] == b'\r' {
        index += 1;
    }
    if index >= bytes.len() || bytes[index] != b'\n' {
        return None;
    }
    index += 1;
    Some(rest[index..].trim_start())
}

fn strip_fence_and_closer(body: &str) -> &str {
    if let Some(mut inner) = strip_json_fence(body) {
        inner = inner.trim_end();
        if let Some(without) = inner.strip_suffix("```") {
            inner = without.trim_end();
        }
        inner
    } else {
        body
    }
}

struct Lenient {
    chars: Vec<char>,
    index: usize,
    cut_ok: bool,
    cut: bool,
}

impl Lenient {
    fn new(text: &str) -> Self {
        Self {
            chars: text.chars().collect(),
            index: 0,
            cut_ok: false,
            cut: false,
        }
    }

    fn peek(&mut self) -> Option<char> {
        while self.index < self.chars.len() && self.chars[self.index].is_whitespace() {
            self.index += 1;
        }
        self.chars.get(self.index).copied()
    }

    fn string(&mut self) -> Result<String, ()> {
        let quote = self.chars[self.index];
        self.index += 1;
        let mut out = String::new();
        while self.index < self.chars.len() {
            let ch = self.chars[self.index];
            if ch == quote {
                self.index += 1;
                return Ok(out);
            }
            if ch == '\\' {
                self.index += 1;
                let next = self.chars.get(self.index).copied();
                if self.cut_ok
                    && (next.is_none()
                        || (next == Some('u')
                            && self.chars.len() - self.index - 1 < 4
                            && self.chars[self.index + 1..]
                                .iter()
                                .all(|c| c.is_ascii_hexdigit())))
                {
                    self.index = self.chars.len();
                    self.cut = true;
                    return Ok(out);
                }
                if next == Some('u')
                    && self.index + 5 <= self.chars.len()
                    && self.chars[self.index + 1..self.index + 5]
                        .iter()
                        .all(|c| c.is_ascii_hexdigit())
                {
                    let hex: String = self.chars[self.index + 1..self.index + 5].iter().collect();
                    let code = u32::from_str_radix(&hex, 16).map_err(|_| ())?;
                    self.index += 5;
                    if (0xD800..=0xDBFF).contains(&code)
                        && self.chars.get(self.index) == Some(&'\\')
                        && self.chars.get(self.index + 1) == Some(&'u')
                        && self.index + 6 <= self.chars.len()
                        && self.chars[self.index + 2..self.index + 6]
                            .iter()
                            .all(|c| c.is_ascii_hexdigit())
                    {
                        let low_hex: String =
                            self.chars[self.index + 2..self.index + 6].iter().collect();
                        let low = u32::from_str_radix(&low_hex, 16).map_err(|_| ())?;
                        if (0xDC00..=0xDFFF).contains(&low) {
                            let combined = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            if let Some(character) = char::from_u32(combined) {
                                out.push(character);
                            }
                            self.index += 6;
                            continue;
                        }
                    }
                    match char::from_u32(code) {
                        Some(character) => out.push(character),
                        None => return Err(()),
                    }
                    continue;
                }
                let escaped = match next {
                    Some('"') => '"',
                    Some('\'') => '\'',
                    Some('\\') => '\\',
                    Some('/') => '/',
                    Some('b') => '\u{08}',
                    Some('f') => '\u{0c}',
                    Some('n') => '\n',
                    Some('r') => '\r',
                    Some('t') => '\t',
                    _ => return Err(()),
                };
                out.push(escaped);
            } else {
                out.push(ch);
            }
            self.index += 1;
        }
        if self.cut_ok {
            self.cut = true;
            return Ok(out);
        }
        Err(())
    }

    fn value(&mut self, depth: usize) -> Result<Value, ()> {
        if depth > 64 {
            return Err(());
        }
        match self.peek().ok_or(())? {
            '{' => self.object(depth + 1),
            '[' => self.array(depth + 1),
            '"' | '\'' => self.string().map(Value::String),
            _ => {
                let start = self.index;
                while self.index < self.chars.len() {
                    let ch = self.chars[self.index];
                    if ch.is_whitespace() || matches!(ch, ',' | ']' | '}' | ':') {
                        break;
                    }
                    self.index += 1;
                }
                if self.index == start {
                    return Err(());
                }
                let token: String = self.chars[start..self.index].iter().collect();
                match token.as_str() {
                    "true" | "True" => Ok(Value::Bool(true)),
                    "false" | "False" => Ok(Value::Bool(false)),
                    "null" | "None" => Ok(Value::Null),
                    _ => serde_json::from_str::<Value>(&token).map_err(|_| ()),
                }
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, ()> {
        self.index += 1;
        let mut out = Map::new();
        loop {
            let Some(ch) = self.peek() else {
                self.index += 1;
                return Ok(Value::Object(out));
            };
            if ch == '}' {
                self.index += 1;
                return Ok(Value::Object(out));
            }
            if ch == ',' {
                self.index += 1;
                continue;
            }
            if ch != '"' && ch != '\'' {
                return Err(());
            }
            let key = self.string()?;
            let next = self.peek();
            if next == Some(':') {
                self.index += 1;
                let value = self.value(depth)?;
                out.insert(key, value);
            } else if matches!(next, Some(',' | '}') | None) {
                // A bare string where a member belongs is dropped.
            } else {
                return Err(());
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, ()> {
        self.index += 1;
        let mut out = Vec::new();
        loop {
            let Some(ch) = self.peek() else {
                self.index += 1;
                return Ok(Value::Array(out));
            };
            if ch == ']' {
                self.index += 1;
                return Ok(Value::Array(out));
            }
            if ch == ',' {
                self.index += 1;
                continue;
            }
            let value = self.value(depth)?;
            out.push(value);
            let next = self.peek();
            if !matches!(next, Some(',' | ']') | None) {
                return Err(());
            }
        }
    }

    fn rest_index(&self) -> usize {
        self.chars[..self.index.min(self.chars.len())]
            .iter()
            .map(|ch| ch.len_utf8())
            .sum()
    }
}

/// Port of reference `lenient_json`: the JSON array or object the text meant
/// to be, reading past a trailing/doubled comma, single quotes, Python
/// `True`/`False`/`None`, a bare string between members, brackets left open
/// at the end and extra closers at the end. Anything else is an error. Valid
/// JSON is read by callers first, as in reference.
pub fn lenient_json(text: &str) -> Result<Value, ToolError> {
    let mut t = text.trim();
    if let Some(inner) = strip_json_fence(t) {
        let inner = inner.trim_end();
        t = inner
            .strip_suffix("```")
            .map(str::trim_end)
            .unwrap_or(inner);
    }
    if !(t.starts_with('[') || t.starts_with('{')) || t.len() > LENIENT_MAX {
        return Err(ToolError::MalformedCall(
            "not an array or object".to_string(),
        ));
    }
    let mut reader = Lenient::new(t);
    let value = reader
        .value(0)
        .map_err(|_| ToolError::MalformedCall("malformed lenient JSON".to_string()))?;
    let rest = &t[reader.rest_index()..];
    if !rest
        .chars()
        .all(|ch| ch == ']' || ch == '}' || ch == ')' || ch.is_whitespace())
    {
        return Err(ToolError::MalformedCall("text after the value".to_string()));
    }
    Ok(value)
}

/// Port of reference `cut_arguments`: the members a call's JSON-object arguments
/// got before the output ended inside them. Every complete `"key": value`
/// pair, and a string value the text ends inside as far as it goes, are
/// returned. A cut non-string value and a cut key are left out. `{}` when
/// nothing is recoverable; `None` when the text is not an object cut short.
pub fn cut_arguments(text: &str) -> Option<Map<String, Value>> {
    let t = text.trim();
    if !t.starts_with('{') || t.len() > LENIENT_MAX {
        return None;
    }
    let mut reader = Lenient::new(t);
    reader.cut_ok = true;
    reader.index = 1;
    let first = reader.peek();
    if let Some(ch) = first {
        if ch != '"' && ch != '\'' {
            return None;
        }
    }
    let mut out = Map::new();
    while let Some(ch) = reader.peek() {
        if ch == '}' {
            break;
        }
        if ch == ',' {
            reader.index += 1;
            continue;
        }
        if ch != '"' && ch != '\'' {
            break;
        }
        let key = match reader.string() {
            Ok(key) => key,
            Err(_) => break,
        };
        if reader.cut || reader.peek() != Some(':') {
            break;
        }
        reader.index += 1;
        let value = match reader.value(0) {
            Ok(value) => value,
            Err(_) => break,
        };
        if reader.cut {
            if let Value::String(_) = value {
                out.insert(key, value);
            }
            break;
        }
        if reader.index >= reader.chars.len() && !value.is_string() {
            break;
        }
        out.insert(key, value);
    }
    Some(out)
}

/// Port of reference `tool_arguments`: a tool call's arguments from a client's
/// history to the mapping the template renders. `declared` is the tool's
/// parameter names (or `None` when unknown): a tool that really declares a
/// parameter `arguments` keeps the old `{"arguments": <raw>}` form. Text that
/// starts like an object but is not valid JSON is recovered with
/// [`cut_arguments`].
pub fn tool_arguments(
    raw: Option<&Value>,
    declared: Option<&HashSet<String>>,
) -> Map<String, Value> {
    let empty = Map::new();
    let Some(raw) = raw else {
        return empty;
    };
    match raw {
        Value::Null => empty,
        Value::String(text) if text.trim().is_empty() => empty,
        Value::Object(map) => map.clone(),
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(map)) => map,
            Ok(_) => {
                let mut out = Map::new();
                out.insert("arguments".to_string(), Value::String(text.clone()));
                out
            }
            Err(_) => {
                if declared.is_none() || !declared.is_some_and(|names| names.contains("arguments"))
                {
                    if let Some(cut) = cut_arguments(text) {
                        return cut;
                    }
                }
                let mut out = Map::new();
                out.insert("arguments".to_string(), Value::String(text.clone()));
                out
            }
        },
        other => {
            let mut out = Map::new();
            out.insert(
                "arguments".to_string(),
                Value::String(python_json_dumps(other)),
            );
            out
        }
    }
}

// ------------------------------------------------------------------------------------------------ XML call parsing

const FOLLOWERS: [&str; 3] = ["</<", "</invoke>", "<parameter name="];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    End,
    Continue,
}

fn preview(body: &str) -> String {
    body.chars().take(80).collect()
}

fn param_name(opener: &str, declared: Option<&HashSet<String>>) -> Option<String> {
    let name = opener
        .trim_start()
        .split(|ch: char| ch.is_whitespace() || ch == '<' || ch == '>')
        .next()
        .unwrap_or("");
    if declared.is_some_and(|names| names.contains(name)) {
        return Some(name.to_string());
    }
    if name.is_empty()
        || matches!(name, "function" | "think" | "parameter")
        || name.eq_ignore_ascii_case("null")
        || name.eq_ignore_ascii_case("none")
    {
        None
    } else {
        Some(name.to_string())
    }
}

fn close_len(text: &str, at: usize, closer: Option<&str>) -> usize {
    if text[at..].starts_with(PARAMETER_CLOSE) {
        PARAMETER_CLOSE.len()
    } else if let Some(closer) = closer {
        if text[at..].starts_with(closer) {
            closer.len()
        } else {
            0
        }
    } else {
        0
    }
}

fn next_closer(text: &str, start: usize, closer: Option<&str>) -> Option<usize> {
    let param = text[start..].find(PARAMETER_CLOSE).map(|rel| start + rel);
    let custom = closer.and_then(|closer| text[start..].find(closer).map(|rel| start + rel));
    match (param, custom) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn count_quoted_opens(text: &str) -> usize {
    let mut count = 0;
    let mut pos = 0;
    while let Some(rel) = text[pos..].find(FUNCTION_OPEN) {
        let start = pos + rel;
        let name_start = start + FUNCTION_OPEN.len();
        let Some(gt_rel) = text[name_start..].find('>') else {
            break;
        };
        let gt = name_start + gt_rel;
        let name = &text[name_start..gt];
        if !name.is_empty()
            && !name
                .chars()
                .any(|ch| ch == '<' || ch == '>' || ch.is_whitespace())
        {
            let after = text[gt + 1..].trim_start();
            if after.starts_with(PARAMETER_OPEN) || after.starts_with(FUNCTION_CLOSE) {
                count += 1;
            }
        }
        pos = gt + 1;
    }
    count
}

fn nested_close(text: &str, at: usize) -> bool {
    let before = &text[..at];
    let opens = before.matches(PARAMETER_OPEN).count();
    let closes = before.matches(PARAMETER_CLOSE).count();
    if opens <= closes {
        return false;
    }
    let Some(last_open) = before.rfind(PARAMETER_OPEN) else {
        return false;
    };
    !before[last_open..].contains('\n')
}

fn match_close_sequence(after: &str) -> Option<usize> {
    let rest = after.strip_prefix(FUNCTION_CLOSE).unwrap_or(after);
    let trimmed = rest.trim_start();
    let remaining = trimmed.strip_prefix(TOOL_CALL_CLOSE)?;
    Some(after.len() - remaining.len())
}

fn close_verdict(after: &str) -> Verdict {
    if let Some(end) = match_close_sequence(after) {
        let rest = after[end..].trim_start();
        if rest.is_empty() || rest.starts_with(TOOL_CALL_OPEN) {
            return Verdict::End;
        }
        if rest.contains(TOOL_CALL_OPEN) {
            return Verdict::End;
        }
        if rest.contains(PARAMETER_CLOSE)
            || rest.contains(TOOL_CALL_CLOSE)
            || rest.contains(FUNCTION_CLOSE)
        {
            return Verdict::Continue;
        }
        Verdict::End
    } else {
        let tail = after
            .strip_prefix(FUNCTION_CLOSE)
            .map(str::trim_start)
            .unwrap_or(after);
        if !after.starts_with(FUNCTION_CLOSE)
            || tail.starts_with(TOOL_CALL_OPEN)
            || tail.starts_with(FUNCTION_OPEN)
        {
            return Verdict::End;
        }
        if tail.contains(PARAMETER_CLOSE)
            || tail.contains(FUNCTION_CLOSE)
            || tail.contains(TOOL_CALL_CLOSE)
        {
            Verdict::Continue
        } else {
            Verdict::End
        }
    }
}

/// `after` starts with a damaged opener `<=NAME>` or a stray closer `</NAME>`
/// standing where `</function>` belongs (followed by `</tool_call>`).
fn follower_form(after: &str) -> bool {
    if let Some(rest) = after.strip_prefix("<=") {
        if let Some(gt) = rest.find('>') {
            let name = &rest[..gt];
            if !name.is_empty()
                && !name
                    .chars()
                    .any(|ch| ch.is_whitespace() || ch == '<' || ch == '>')
            {
                return true;
            }
        }
    }
    if let Some(rest) = after.strip_prefix("</") {
        let end = rest
            .find(|ch: char| ch == '>' || ch.is_whitespace() || matches!(ch, '/' | '=' | '<'))
            .unwrap_or(rest.len());
        if end > 0
            && rest[end..].starts_with('>')
            && !matches!(&rest[..end], "parameter" | "function" | "tool_call")
        {
            let tail = rest[end + 1..].trim_start();
            return tail.starts_with(TOOL_CALL_CLOSE);
        }
    }
    false
}

fn parse_colon_opener(s: &str) -> Option<(Option<String>, usize, Option<String>)> {
    let rest = s.strip_prefix(PARAMETER_OPEN)?;
    let name_end = rest
        .find(|ch: char| ch.is_whitespace() || matches!(ch, '<' | '>' | ':' | '='))
        .unwrap_or(rest.len());
    if name_end == 0 {
        return None;
    }
    let name = &rest[..name_end];
    let rest = rest[name_end..].strip_prefix(':')?;
    let rest = rest.trim_start_matches([' ', '\t']);
    let newline = rest.find('\n')?;
    let line = &rest[..newline];
    if line.contains('<') || line.contains('>') {
        return None;
    }
    let mut value = line.trim();
    if let Some(stripped) = value.strip_prefix('"') {
        value = stripped;
        if let Some(stripped) = value.strip_suffix('"') {
            value = stripped;
        }
    }
    // len from `<parameter=` through the newline, plus an optional `</parameter>`.
    let consumed_to_newline = PARAMETER_OPEN.len() + (s.len() - rest.len()) + newline + 1;
    let tail = rest[newline + 1..].trim_start();
    let tail_consumed = rest.len() - (newline + 1) - tail.len()
        + if tail.starts_with(PARAMETER_CLOSE) {
            PARAMETER_CLOSE.len()
        } else {
            0
        };
    Some((
        param_name(name, None),
        consumed_to_newline + tail_consumed,
        Some(value.to_string()),
    ))
}

fn parse_named_parameter_name(after: &str) -> Option<(String, usize)> {
    let rest = after.strip_prefix("<parameter")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let mut index = 0;
    let bytes = rest.as_bytes();
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    let remaining = &rest[index..];
    let after_name = remaining.strip_prefix("name")?;
    index += remaining.len() - after_name.len();
    let bytes = rest.as_bytes();
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    if bytes.get(index) != Some(&b'=') {
        return None;
    }
    index += 1;
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    if bytes.get(index) == Some(&b'"') {
        index += 1;
    }
    let name_start = index;
    while index < bytes.len()
        && !matches!(
            bytes[index],
            b'"' | b'<' | b'>' | b' ' | b'\t' | b'\r' | b'\n'
        )
    {
        index += 1;
    }
    if index == name_start {
        return None;
    }
    let name = rest[name_start..index].to_string();
    if bytes.get(index) == Some(&b'"') {
        index += 1;
    }
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    if bytes.get(index) != Some(&b'>') {
        return None;
    }
    Some((name, "<parameter".len() + index + 1))
}

/// Port of reference `opener_at` for whole (final) text: the parameter opener
/// `s` starts with, `(name, consumed length, inline value)`.
fn opener_at(
    s: &str,
    names: Option<&HashSet<String>>,
) -> Option<(Option<String>, usize, Option<String>)> {
    let names = names.filter(|names| !names.is_empty());
    if s.starts_with(PARAMETER_OPEN) {
        let line_end = s.find('\n').unwrap_or(s.len());
        let line = &s[..line_end];
        if let Some(gt) = line.find('>') {
            let name = param_name(&s[PARAMETER_OPEN.len()..gt], names);
            return Some((name, gt + 1, None));
        }
        if line_end < s.len() {
            if let Some(colon) = parse_colon_opener(s) {
                return Some(colon);
            }
            return Some((None, line_end, None));
        }
        return None;
    }
    let names = names?;
    if s.starts_with("<parameter") {
        if let Some((name, length)) = parse_named_parameter_name(s) {
            return if names.contains(&name) {
                Some((Some(name), length, None))
            } else {
                None
            };
        }
    }
    if let Some(rest) = s.strip_prefix('<') {
        let rest = rest.strip_prefix('/').unwrap_or(rest);
        let rest = rest.strip_prefix('=').unwrap_or(rest);
        let end = rest
            .find(|ch: char| ch == '<' || ch == '>' || ch == '=' || ch == '/' || ch.is_whitespace())
            .unwrap_or(rest.len());
        if end > 0 && rest[end..].starts_with('>') {
            let name = &rest[..end];
            if names.contains(name) {
                return Some((
                    Some(name.to_string()),
                    1 + (s.len() - 1 - rest.len()) + end + 1,
                    None,
                ));
            }
        }
    }
    None
}

/// Where a parameter value ended (byte offset), like reference's `param_end`
/// with `final=True`. `hold` mirrors the flag passed by `function_end` /
/// `parse_tool_call` / `call_end`.
fn param_end(
    text: &str,
    name: Option<&str>,
    hold: bool,
    allow_reopen: bool,
    names: Option<&HashSet<String>>,
    closer: Option<&str>,
) -> Option<usize> {
    let names = names.filter(|names| !names.is_empty());
    let mut at = next_closer(text, 0, closer);
    while let Some(index) = at {
        if count_quoted_opens(&text[..index]) <= text[..index].matches(FUNCTION_CLOSE).count() {
            if hold && text[index..].starts_with(PARAMETER_CLOSE) && nested_close(text, index) {
                let skip_to = index + PARAMETER_CLOSE.len();
                let after = text[skip_to..].trim_start();
                if after.starts_with(FUNCTION_CLOSE) || after.starts_with(TOOL_CALL_CLOSE) {
                    if close_verdict(after) == Verdict::End {
                        return Some(skip_to);
                    }
                } else if after.starts_with(PARAMETER_OPEN) {
                    if let Some(gt) = after.find('>') {
                        let pname = param_name(&after[PARAMETER_OPEN.len()..gt], names);
                        if names.is_none_or(|set| {
                            pname
                                .as_ref()
                                .is_some_and(|candidate| set.contains(candidate))
                        }) {
                            return Some(skip_to);
                        }
                    }
                }
                at = next_closer(text, index + 1, closer);
                continue;
            }
            let close_at = close_len(text, index, closer);
            let after = text[index + close_at..].trim_start();
            if after.starts_with(PARAMETER_OPEN) {
                let Some(gt) = after.find('>') else {
                    return Some(index);
                };
                let reopened = after[PARAMETER_OPEN.len()..gt].trim();
                if !allow_reopen || name != Some(reopened) {
                    return Some(index);
                }
            } else if after.starts_with(FUNCTION_CLOSE) || after.starts_with(TOOL_CALL_CLOSE) {
                let verdict = if hold {
                    close_verdict(after)
                } else {
                    Verdict::End
                };
                if verdict == Verdict::End {
                    return Some(index);
                }
            } else if FOLLOWERS.iter().any(|follower| after.starts_with(follower))
                || follower_form(after)
            {
                return Some(index);
            } else if let Some(set) = names {
                if opener_at(after, Some(set)).is_some() {
                    return Some(index);
                }
            } else {
                let undecided = after.is_empty()
                    || PARAMETER_OPEN.starts_with(after)
                    || FUNCTION_CLOSE.starts_with(after)
                    || TOOL_CALL_CLOSE.starts_with(after)
                    || FOLLOWERS.iter().any(|follower| follower.starts_with(after));
                if undecided {
                    return Some(index);
                }
            }
            // Otherwise the close is part of the value (prose follows it); keep
            // walking to the next `</parameter>`.
        }
        at = next_closer(text, index + 1, closer);
    }
    None
}

/// Port of reference `function_end`: where a `<function=NAME>…</function>` at
/// the start of `text` ends (just past `</function>`). `names` enables the
/// recovery-aware parameter-name handling.
pub fn function_end(text: &str, names: Option<&HashSet<String>>) -> Option<usize> {
    let trimmed = text.trim_start();
    let mut pos = text.len() - trimmed.len();
    if !trimmed.starts_with(FUNCTION_OPEN) {
        return None;
    }
    let gt = text[pos..].find('>')? + pos;
    pos = gt + 1;
    loop {
        let rest = &text[pos..];
        let s = rest.trim_start();
        pos += rest.len() - s.len();
        if s.starts_with(PARAMETER_OPEN) {
            let gt = s.find('>')? + pos;
            let opener = text[pos..gt].split_once('=').map(|(_, name)| name)?;
            let pname = param_name(opener, names);
            let end = param_end(&text[gt + 1..], pname.as_deref(), false, true, None, None)?;
            pos = gt + 1 + end + close_len(&text[gt + 1..], end, None);
        } else if s.starts_with(FUNCTION_CLOSE) {
            return Some(pos + FUNCTION_CLOSE.len());
        } else {
            return None;
        }
    }
}

/// Port of reference `call_end`: where a tool call's body ends — the start of
/// its `</tool_call>` — found by walking its parameters, so a value may
/// contain the closing tag. `None` when incomplete or when the body is not
/// in the XML call format and has no `</tool_call>`.
fn call_end(text: &str, names: Option<&HashSet<String>>) -> Option<usize> {
    let trimmed = text.trim_start();
    let mut pos = text.len() - trimmed.len();
    if !trimmed.starts_with(FUNCTION_OPEN) {
        return text.find(TOOL_CALL_CLOSE);
    }
    let gt = text[pos..].find('>')? + pos;
    pos = gt + 1;
    let mut seen: HashSet<String> = HashSet::new();
    loop {
        let rest = &text[pos..];
        let s = rest.trim_start();
        pos += rest.len() - s.len();
        let remaining_names = names.map(|set| {
            set.iter()
                .filter(|name| !seen.contains(*name))
                .cloned()
                .collect::<HashSet<String>>()
        });
        let got = if remaining_names.is_some() && !s.starts_with(FUNCTION_CLOSE) {
            opener_at(s, remaining_names.as_ref())
        } else {
            None
        };
        if let Some((pname, length, inline)) = got {
            if let Some(name) = pname.clone() {
                seen.insert(name);
            }
            if inline.is_some() {
                pos += length;
                continue;
            }
            let closer = match &pname {
                Some(name) if s.starts_with(&format!("<{name}>")) => Some(format!("</{name}>")),
                _ => None,
            };
            let names_for_value = names.map(|set| {
                set.iter()
                    .filter(|name| !seen.contains(*name) && Some(name.as_str()) != pname.as_deref())
                    .cloned()
                    .collect::<HashSet<String>>()
            });
            let end = param_end(
                &text[pos + length..],
                pname.as_deref(),
                true,
                true,
                names_for_value.as_ref(),
                closer.as_deref(),
            )?;
            pos = pos + length + end + close_len(&text[pos + length..], end, closer.as_deref());
        } else if s.starts_with(PARAMETER_OPEN) {
            let gt = text[pos..].find('>')? + pos;
            let opener = text[pos..gt].split_once('=').map(|(_, name)| name)?;
            let pname = param_name(opener, names);
            let names_for_value = names.map(|set| {
                set.iter()
                    .filter(|name| !seen.contains(*name) && Some(name.as_str()) != pname.as_deref())
                    .cloned()
                    .collect::<HashSet<String>>()
            });
            let end = param_end(
                &text[gt + 1..],
                pname.as_deref(),
                true,
                true,
                names_for_value.as_ref(),
                None,
            )?;
            if let Some(name) = pname.clone() {
                seen.insert(name);
            }
            pos = gt + 1 + end + close_len(&text[gt + 1..], end, None);
        } else if s.starts_with(FUNCTION_CLOSE) {
            let rest = &text[pos + FUNCTION_CLOSE.len()..];
            let after = rest.trim_start();
            if after.starts_with(TOOL_CALL_CLOSE) {
                return Some(pos + FUNCTION_CLOSE.len() + (rest.len() - after.len()));
            }
            if TOOL_CALL_CLOSE.starts_with(after) {
                return None;
            }
            return text[pos..].find(TOOL_CALL_CLOSE).map(|rel| pos + rel);
        } else if s.is_empty() || PARAMETER_OPEN.starts_with(s) || FUNCTION_CLOSE.starts_with(s) {
            return None;
        } else {
            return text[pos..].find(TOOL_CALL_CLOSE).map(|rel| pos + rel);
        }
    }
}

fn raw_decode_object(body: &str) -> Option<(Value, usize)> {
    if !body.starts_with('{') {
        return None;
    }
    let bytes = body.as_bytes();
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escaped = false;
    for (index, byte) in bytes.iter().copied().enumerate() {
        let ch = byte as char;
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let parsed = serde_json::from_str::<Value>(&body[..=index]).ok()?;
                    if parsed.is_object() {
                        return Some((parsed, index + 1));
                    }
                    return None;
                }
            }
            _ => {}
        }
    }
    None
}

fn json_args(
    s: &str,
    props: &Map<String, Value>,
    notes: &mut Vec<String>,
) -> Option<(Map<String, Value>, usize)> {
    let t = s.strip_prefix(ARGUMENTS_OPEN)?;
    let body = t.trim_start();
    let leading = t.len() - body.len();
    let (parsed, end) = raw_decode_object(body)?;
    let object = parsed.as_object()?;
    let tail = &body[end..];
    let after = tail.trim_start();
    let tail_len = tail.len() - after.len()
        + if after.starts_with("</arguments>") {
            "</arguments>".len()
        } else if after.starts_with(PARAMETER_CLOSE) {
            PARAMETER_CLOSE.len()
        } else {
            0
        };
    let mut args = Map::new();
    for (key, value) in object {
        let declared = props.get(key).and_then(declared_type);
        if let Value::String(text) = value {
            if declared.is_some() && !declares(declared.as_deref(), "string") {
                match coerce_value(text, declared.as_deref(), notes) {
                    Some(coerced) => {
                        args.insert(key.clone(), coerced);
                    }
                    None => continue,
                }
                continue;
            }
        }
        args.insert(key.clone(), value.clone());
    }
    Some((args, ARGUMENTS_OPEN.len() + leading + end + tail_len))
}

fn unwrap_arguments(args: &Map<String, Value>, props: &Map<String, Value>) -> bool {
    args.len() == 1
        && args.get("arguments").is_some_and(Value::is_object)
        && !props.contains_key("arguments")
}

/// Port of reference `parse_tool_call`:
/// `<function=NAME>\n<parameter=P>\nVALUE\n</parameter>…</function>` → call.
/// Values are JSON-decoded through [`coerce_value`] when the tool's schema
/// says the parameter is not a string (or read as JSON when there is no
/// schema and they parse). With `recover`, the recovery branches are applied:
/// `<arguments>` / JSON-object bodies, damaged parameter openers, element
/// forms, the `<arguments>` unwrap, and an error when every opener was
/// unreadable. `notes` receives the damaged-JSON notices reference appends.
pub fn parse_tool_call(
    body: &str,
    schema: Option<&ToolDefinition>,
    notes: &mut Vec<String>,
    recover: bool,
) -> Result<ToolCall, ToolError> {
    let body = body.trim();
    let malformed = || ToolError::MalformedCall(format!("malformed tool call: {}", preview(body)));
    if !body.starts_with(FUNCTION_OPEN) || !body.contains('>') {
        return Err(malformed());
    }
    let gt = body.find('>').expect("checked above");
    let name = body[FUNCTION_OPEN.len()..gt].trim().to_string();
    let mut rest = &body[gt + 1..];
    let props: Map<String, Value> = schema
        .and_then(ToolDefinition::properties)
        .cloned()
        .unwrap_or_default();
    let all_names: HashSet<String> = props.keys().cloned().collect();
    let mut args = Map::new();

    if recover && rest.trim_start().starts_with(ARGUMENTS_OPEN) {
        let s = rest.trim_start();
        let Some((got, consumed)) = json_args(s, &props, notes) else {
            return Err(malformed());
        };
        args.extend(got);
        rest = &s[consumed..];
    } else if recover && rest.trim_start().starts_with('{') {
        let s = rest.trim_start();
        let synthetic = format!("{ARGUMENTS_OPEN}{s}");
        if let Some((got, consumed)) = json_args(&synthetic, &props, notes) {
            let remainder = &s[consumed - ARGUMENTS_OPEN.len()..];
            let trimmed = remainder.trim_start();
            let after_close = trimmed.strip_prefix(FUNCTION_CLOSE).unwrap_or(trimmed);
            if after_close.trim().is_empty() {
                args.extend(got);
                rest = "";
            }
        }
    }

    let mut openers = 0usize;
    let mut dropped = 0usize;
    loop {
        let unset: HashSet<String> = props
            .keys()
            .filter(|key| !args.contains_key(*key))
            .cloned()
            .collect();
        let mut opener_text = rest.trim_start();
        let mut got = if recover && !opener_text.starts_with(PARAMETER_OPEN) {
            opener_at(opener_text, Some(&unset))
        } else {
            None
        };
        if got.is_none() {
            let Some(index) = rest.find(PARAMETER_OPEN) else {
                break;
            };
            rest = &rest[index..];
            opener_text = rest.trim_start();
            if recover {
                got = opener_at(opener_text, Some(&unset));
            }
            if got.is_none() {
                let Some(inner_gt) = opener_text.find('>') else {
                    return Err(malformed());
                };
                got = Some((
                    param_name(
                        &opener_text[PARAMETER_OPEN.len()..inner_gt],
                        Some(&all_names),
                    ),
                    inner_gt + 1,
                    None,
                ));
            }
        }
        let Some((pname, length, inline)) = got else {
            break;
        };
        openers += 1;
        if pname.is_none() {
            dropped += 1;
        }
        let closer = if recover
            && pname
                .as_deref()
                .is_some_and(|name| opener_text.starts_with(&format!("<{name}>")))
        {
            Some(format!("</{}>", pname.as_deref().unwrap_or("")))
        } else {
            None
        };
        rest = &opener_text[length..];
        let declared = pname
            .as_deref()
            .and_then(|name| props.get(name))
            .and_then(declared_type);
        let value = if let Some(inline) = inline {
            inline
        } else {
            let names_for_value = if recover {
                Some(
                    props
                        .keys()
                        .filter(|key| {
                            !args.contains_key(*key) && Some(key.as_str()) != pname.as_deref()
                        })
                        .cloned()
                        .collect::<HashSet<String>>(),
                )
            } else {
                None
            };
            let allow_reopen = declared.is_none() || declares(declared.as_deref(), "string");
            let end = param_end(
                rest,
                pname.as_deref(),
                true,
                allow_reopen,
                names_for_value.as_ref(),
                closer.as_deref(),
            );
            match end {
                Some(end) => {
                    let mut value = rest[..end].to_string();
                    rest = &rest[end + close_len(rest, end, closer.as_deref())..];
                    if let Some(stripped) = value.strip_prefix('\n') {
                        value = stripped.to_string();
                    }
                    if let Some(stripped) = value.strip_suffix('\n') {
                        value = stripped.to_string();
                    }
                    value
                }
                None => {
                    let value = rest.to_string();
                    rest = "";
                    value
                }
            }
        };
        if let Some(pname) = pname {
            if let Some(coerced) = coerce_value(&value, declared.as_deref(), notes) {
                args.insert(pname, coerced);
            }
        }
    }
    if recover && openers > 0 && dropped == openers && args.is_empty() {
        return Err(ToolError::MalformedCall(format!(
            "malformed tool call: no readable parameter: {}",
            preview(body)
        )));
    }
    if recover && unwrap_arguments(&args, &props) {
        if let Some(Value::Object(inner)) = args.remove("arguments") {
            args = inner;
        }
    }
    Ok(ToolCall::new(name, args))
}

/// Port of reference `json_tool_call`: `{"name": N, "arguments": {...}}` (or
/// `"parameters"`, arguments as a JSON string, optionally fenced) for a
/// declared tool → its call; anything else → `None`.
pub fn json_tool_call(body: &str, tools: &[ToolDefinition]) -> Option<ToolCall> {
    let body = strip_fence_and_closer(body.trim());
    let parsed = serde_json::from_str::<Value>(body).ok()?;
    let object = parsed.as_object()?;
    let name = object.get("name").and_then(Value::as_str)?;
    let definition = tools.iter().find(|tool| tool.name == name)?;
    let mut args = object
        .get("arguments")
        .or_else(|| object.get("parameters"))
        .cloned()
        .unwrap_or(Value::Null);
    if let Value::String(text) = &args {
        args = serde_json::from_str::<Value>(text).ok()?;
    }
    if args.is_null() {
        args = Value::Object(Map::new());
    }
    let map = args.as_object()?.clone();
    Some(ToolCall::new(definition.name.clone(), map))
}

fn invoke_open(raw: &str) -> Option<(String, usize)> {
    let rest = raw.trim_start();
    let after = rest.strip_prefix("<invoke")?;
    let mut index = 0;
    let bytes = after.as_bytes();
    if !after.starts_with(char::is_whitespace) {
        return None;
    }
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    let remaining = &after[index..];
    let after_name = remaining.strip_prefix("name")?;
    index += remaining.len() - after_name.len();
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    if bytes.get(index) != Some(&b'=') {
        return None;
    }
    index += 1;
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    let quoted = bytes.get(index) == Some(&b'"');
    if quoted {
        index += 1;
    }
    let name_start = index;
    while index < bytes.len() && !matches!(bytes[index], b'"' | b'<' | b'>' | b'\n' | b' ' | b'\t')
    {
        index += 1;
    }
    if index == name_start {
        return None;
    }
    let name = after[name_start..index].to_string();
    if quoted {
        if bytes.get(index) != Some(&b'"') {
            return None;
        }
        index += 1;
    }
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    if bytes.get(index) != Some(&b'>') {
        return None;
    }
    Some((name, rest.len() - after.len() + index + 1))
}

fn parse_invoke_parameter(s: &str) -> Option<(String, usize)> {
    let (name, length) = parse_named_parameter_name(s)?;
    Some((name, length))
}

/// Port of reference `invoke_to_template`: an `<invoke name="T">…</invoke>`
/// call body rewritten to `<function=T>` / `<parameter=K>` / `</function>`,
/// rewriting only parameters where the invoke structure has them.
pub fn invoke_to_template(raw: &str) -> Option<String> {
    let trimmed = raw.trim_start();
    let (name, open_len) = invoke_open(trimmed)?;
    let inner = &trimmed[open_len..];
    let inner = inner.strip_suffix("</invoke>").unwrap_or(inner);
    let mut out = format!("{FUNCTION_OPEN}{name}>");
    let mut rest = inner;
    let mut expect_param = true;
    loop {
        if expect_param {
            let stripped = rest.trim_start();
            if let Some((param, consumed)) = parse_invoke_parameter(stripped) {
                let whitespace = rest.len() - stripped.len();
                out.push_str(&rest[..whitespace]);
                out.push_str(&format!("{PARAMETER_OPEN}{param}>"));
                rest = &stripped[consumed..];
                expect_param = false;
                continue;
            }
        }
        if let Some(pos) = rest.find(PARAMETER_CLOSE) {
            out.push_str(&rest[..pos + PARAMETER_CLOSE.len()]);
            rest = &rest[pos + PARAMETER_CLOSE.len()..];
            expect_param = true;
        } else {
            out.push_str(rest);
            break;
        }
    }
    out.push_str(FUNCTION_CLOSE);
    Some(out)
}

fn invoke_end(text: &str) -> Option<usize> {
    let mut start = 0;
    while let Some(rel) = text[start..].find("</invoke>") {
        let end = start + rel + "</invoke>".len();
        let after = text[end..].trim_start();
        if after.is_empty()
            || after.starts_with(TOOL_CALL_CLOSE)
            || after.starts_with("</function_calls>")
            || after.starts_with(TOOL_CALL_OPEN)
            || after.starts_with("<function_calls>")
            || after.starts_with("<invoke")
        {
            return Some(end);
        }
        start = end;
    }
    None
}

// ------------------------------------------------------------------------------------------------ whole-text output parsing

struct ToolNames<'a> {
    tools: &'a [ToolDefinition],
    aliases: HashMap<String, String>,
    declared_only: bool,
}

impl<'a> ToolNames<'a> {
    fn new(tools: &'a [ToolDefinition], declared_only: bool) -> Self {
        let mut aliases: HashMap<String, HashSet<String>> = HashMap::new();
        for tool in tools {
            let name = &tool.name;
            if !name.is_empty() && name.contains('.') {
                if let Some((namespace, member)) = name.rsplit_once('.') {
                    for alias in [
                        format!("{namespace}__{member}"),
                        format!("{namespace}={member}"),
                        format!("{namespace}_{member}"),
                        member.to_string(),
                    ] {
                        aliases.entry(alias).or_default().insert(name.clone());
                    }
                }
            }
        }
        for tool in tools {
            let name = &tool.name;
            if name.contains("__") {
                aliases
                    .entry(name.replace("__", "_"))
                    .or_default()
                    .insert(name.clone());
                let last = name.rsplit("__").next().unwrap_or("");
                if !last.is_empty() {
                    aliases
                        .entry(last.to_string())
                        .or_default()
                        .insert(name.clone());
                }
            }
        }
        for tool in tools {
            if !tool.name.is_empty() {
                for prefix in ["tools.", "functions.", "default_api."] {
                    aliases
                        .entry(format!("{prefix}{}", tool.name))
                        .or_default()
                        .insert(tool.name.clone());
                }
            }
        }
        for tool in tools {
            let name = &tool.name;
            if name.is_empty() || name.contains('.') {
                continue;
            }
            if let Some(rest) = name.strip_prefix("mcp__") {
                if rest.contains("__") {
                    aliases
                        .entry(rest.to_string())
                        .or_default()
                        .insert(name.clone());
                    let last = rest.rsplit("__").next().unwrap_or("");
                    aliases
                        .entry(format!("mcp__{last}"))
                        .or_default()
                        .insert(name.clone());
                }
            } else if !name.contains("__") {
                aliases
                    .entry(format!("mcp__{name}"))
                    .or_default()
                    .insert(name.clone());
            }
        }
        let exact: HashSet<&str> = tools.iter().map(|tool| tool.name.as_str()).collect();
        let aliases = aliases
            .into_iter()
            .filter(|(alias, names)| names.len() == 1 && !exact.contains(alias.as_str()))
            .map(|(alias, names)| (alias, names.into_iter().next().unwrap_or_default()))
            .collect();
        Self {
            tools,
            aliases,
            declared_only,
        }
    }

    fn exact(&self, name: &str) -> Option<&'a ToolDefinition> {
        self.tools.iter().find(|tool| tool.name == name)
    }

    fn resolve(&self, raw: &str) -> Option<&'a ToolDefinition> {
        if let Some(tool) = self.exact(raw) {
            return Some(tool);
        }
        self.aliases
            .get(raw)
            .and_then(|canonical| self.exact(canonical))
    }

    fn callable(&self, raw: &str) -> bool {
        if self.tools.is_empty() {
            !self.declared_only
        } else {
            self.resolve(raw).is_some()
        }
    }
}

fn code_mask(text: &str) -> Vec<bool> {
    let bytes = text.as_bytes();
    let mut mask = vec![false; bytes.len()];
    let mut in_fence = false;
    let mut line_start = 0;
    for line in text.split_inclusive('\n') {
        let line_end = line_start + line.len();
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            for flag in &mut mask[line_start..line_end] {
                *flag = true;
            }
            in_fence = !in_fence;
        } else if in_fence {
            for flag in &mut mask[line_start..line_end] {
                *flag = true;
            }
        } else {
            let mut open: Option<usize> = None;
            for index in line_start..line_end {
                if bytes[index] == b'`' {
                    if let Some(start) = open.take() {
                        for flag in &mut mask[start..=index] {
                            *flag = true;
                        }
                    } else {
                        open = Some(index);
                    }
                }
            }
            if let Some(start) = open {
                for flag in &mut mask[start..line_end] {
                    *flag = true;
                }
            }
        }
        line_start = line_end;
    }
    mask
}

fn find_outside(text: &str, needle: &str, from: usize, mask: &[bool]) -> Option<usize> {
    let mut position = from;
    while let Some(rel) = text[position..].find(needle) {
        let index = position + rel;
        if !mask.get(index).copied().unwrap_or(false) {
            return Some(index);
        }
        position = index + 1;
    }
    None
}

fn line_start_ok(text: &str, index: usize) -> bool {
    let line_start = text[..index].rfind('\n').map(|pos| pos + 1).unwrap_or(0);
    text[line_start..index]
        .chars()
        .all(|ch| ch == ' ' || ch == '\t')
}

fn find_bare_function(
    text: &str,
    from: usize,
    mask: &[bool],
    names: &ToolNames<'_>,
) -> Option<usize> {
    if names.tools.is_empty() {
        return None;
    }
    let mut position = from;
    while let Some(rel) = text[position..].find(FUNCTION_OPEN) {
        let index = position + rel;
        if !mask.get(index).copied().unwrap_or(false) && line_start_ok(text, index) {
            let name_start = index + FUNCTION_OPEN.len();
            if let Some(gt_rel) = text[name_start..].find('>') {
                let raw = &text[name_start..name_start + gt_rel];
                if names.resolve(raw.trim()).is_some() {
                    return Some(index);
                }
            }
        }
        position = index + 1;
    }
    None
}

fn function_names_for(opener: &str, names: &ToolNames<'_>) -> Option<HashSet<String>> {
    let gt = opener.find('>')?;
    let raw = opener[FUNCTION_OPEN.len()..gt].trim();
    let definition = names.resolve(raw)?;
    let set = definition.parameter_names();
    if set.is_empty() {
        None
    } else {
        Some(set)
    }
}

enum SegmentResult {
    Call(ToolCall),
    Undeclared(String),
    Malformed,
}

fn parse_function_segment(
    segment: &str,
    names: &ToolNames<'_>,
    recover: bool,
    notes: &mut Vec<String>,
    errors: &mut Vec<String>,
) -> SegmentResult {
    if !segment.starts_with(FUNCTION_OPEN) {
        return SegmentResult::Malformed;
    }
    let Some(gt) = segment.find('>') else {
        return SegmentResult::Malformed;
    };
    let raw_name = &segment[FUNCTION_OPEN.len()..gt];
    let trimmed_name = raw_name.trim();
    if trimmed_name.is_empty() {
        return SegmentResult::Malformed;
    }
    if names.tools.is_empty() {
        if names.declared_only {
            return if raw_name == trimmed_name {
                SegmentResult::Undeclared(trimmed_name.to_string())
            } else {
                SegmentResult::Malformed
            };
        }
        return match parse_tool_call(segment, None, notes, recover) {
            Ok(mut call) => {
                call.name = trimmed_name.to_string();
                call.id = None;
                SegmentResult::Call(call)
            }
            Err(error) => {
                if !recover {
                    errors.push(error.to_string());
                }
                SegmentResult::Malformed
            }
        };
    }
    if let Some(definition) = names.resolve(trimmed_name) {
        let canonical = definition.name.clone();
        return match parse_tool_call(segment, Some(definition), notes, recover) {
            Ok(mut call) => {
                call.name = canonical;
                call.id = None;
                SegmentResult::Call(call)
            }
            Err(error) => {
                if !recover {
                    errors.push(error.to_string());
                }
                SegmentResult::Malformed
            }
        };
    }
    if raw_name != trimmed_name {
        // A padded name is never guessed as an undeclared call (reference _finish_call).
        return SegmentResult::Malformed;
    }
    SegmentResult::Undeclared(trimmed_name.to_string())
}

fn parse_parameter_as_function(
    s: &str,
    names: &ToolNames<'_>,
    recover: bool,
    notes: &mut Vec<String>,
    errors: &mut Vec<String>,
) -> Option<ToolCall> {
    let gt = s.find('>')?;
    let raw_name = &s[PARAMETER_OPEN.len()..gt];
    let tool_name = raw_name.trim();
    names.resolve(tool_name)?;
    let synthetic = format!("{FUNCTION_OPEN}{tool_name}>{}", &s[gt + 1..]);
    let fn_names = function_names_for(&synthetic, names);
    let end = function_end(&synthetic, fn_names.as_ref());
    let segment = end.map(|end| &synthetic[..end]).unwrap_or(&synthetic);
    match parse_function_segment(segment, names, recover, notes, errors) {
        SegmentResult::Call(call) => Some(call),
        _ => None,
    }
}

struct BodyParse {
    calls: Vec<ToolCall>,
    raw: String,
    unread: Option<String>,
}

fn json_name(body: &str) -> Option<String> {
    let body = strip_fence_and_closer(body.trim());
    let parsed = serde_json::from_str::<Value>(body).ok()?;
    parsed
        .as_object()?
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Reference `parse_tool_call` accepts a function opener whose `function`
/// keyword or angle-bracket spelling drifted (`<=NAME>`, `<function:NAME>`,
/// `<function =NAME>`, `<NAME>`). Rewrite the leading opener to the canonical
/// form so the shared segment parser applies the same declared-tool rules.
fn normalize_drifted_function_body(body: &str) -> Option<String> {
    let s = body.trim_start();
    if !s.starts_with('<') || s.starts_with(FUNCTION_OPEN) {
        return None;
    }
    let gt = s.find('>')?;
    let inner = s[1..gt].trim();
    let mut name: Option<&str> = None;
    if let Some(rest) = inner.strip_prefix("function") {
        let keyword = rest.is_empty()
            || rest.starts_with('=')
            || rest.starts_with(':')
            || rest.chars().next().is_some_and(char::is_whitespace);
        if keyword {
            let rest = rest.trim_start();
            let rest = rest.strip_prefix('=').or_else(|| rest.strip_prefix(':'))?;
            name = Some(rest.trim());
        }
    }
    if name.is_none() {
        if let Some(rest) = inner.strip_prefix('=') {
            name = Some(rest.trim());
        } else if !inner.is_empty()
            && !inner.starts_with('/')
            && !inner.starts_with('!')
            && !inner.chars().any(char::is_whitespace)
        {
            name = Some(inner);
        }
    }
    let name = name?;
    if name.is_empty() || name.contains('<') || name.contains('=') {
        return None;
    }
    Some(format!("{FUNCTION_OPEN}{name}>{}", &s[gt + 1..]))
}

fn parse_wrapped_body(
    body: &str,
    names: &ToolNames<'_>,
    recover: bool,
    notes: &mut Vec<String>,
    errors: &mut Vec<String>,
) -> BodyParse {
    let normalized;
    let mut trimmed = body.trim();
    if recover {
        if let Some(rewritten) = normalize_drifted_function_body(trimmed) {
            normalized = rewritten;
            trimmed = normalized.trim();
        }
    }
    if recover && (trimmed.starts_with('{') || strip_json_fence(trimmed).is_some()) {
        if let Some(call) = json_tool_call(trimmed, names.tools) {
            return BodyParse {
                calls: vec![call],
                raw: String::new(),
                unread: None,
            };
        }
        let unread = json_name(trimmed).filter(|name| !names.callable(name));
        return BodyParse {
            calls: Vec::new(),
            raw: body.to_string(),
            unread,
        };
    }
    if trimmed.starts_with("<invoke") {
        if recover {
            if let Some(end) = invoke_end(trimmed) {
                let segment = &trimmed[..end];
                if let Some((raw_name, _)) = invoke_open(segment) {
                    let name = raw_name.trim();
                    if !names.callable(name) {
                        return BodyParse {
                            calls: Vec::new(),
                            raw: body.to_string(),
                            unread: Some(name.to_string()),
                        };
                    }
                    let canonical = names
                        .resolve(name)
                        .map(|definition| definition.name.clone())
                        .unwrap_or_else(|| name.to_string());
                    if let Some(template) = invoke_to_template(segment) {
                        match parse_tool_call(&template, names.resolve(name), notes, true) {
                            Ok(mut call) => {
                                call.name = canonical;
                                call.id = None;
                                return BodyParse {
                                    calls: vec![call],
                                    raw: String::new(),
                                    unread: None,
                                };
                            }
                            Err(_) => {
                                return BodyParse {
                                    calls: Vec::new(),
                                    raw: body.to_string(),
                                    unread: None,
                                };
                            }
                        }
                    }
                }
            }
        }
        return BodyParse {
            calls: Vec::new(),
            raw: body.to_string(),
            unread: None,
        };
    }
    if recover && trimmed.starts_with(PARAMETER_OPEN) {
        if let Some(call) = parse_parameter_as_function(trimmed, names, recover, notes, errors) {
            return BodyParse {
                calls: vec![call],
                raw: String::new(),
                unread: None,
            };
        }
        return BodyParse {
            calls: Vec::new(),
            raw: body.to_string(),
            unread: None,
        };
    }
    if !trimmed.starts_with(FUNCTION_OPEN) {
        return BodyParse {
            calls: Vec::new(),
            raw: body.to_string(),
            unread: None,
        };
    }
    let mut calls = Vec::new();
    let mut raw = String::new();
    let mut unread = None;
    let mut cursor = 0;
    loop {
        let rest = &trimmed[cursor..];
        let s = rest.trim_start();
        let lead = rest.len() - s.len();
        if s.is_empty() {
            break;
        }
        if s.starts_with(FUNCTION_OPEN) {
            let fn_names = function_names_for(s, names);
            let legacy_end = function_end(s, fn_names.as_ref());
            let next_after_legacy = legacy_end
                .map(|end| trimmed[cursor + lead + end..].trim_start())
                .unwrap_or("");
            let next_is_call = next_after_legacy.starts_with(FUNCTION_OPEN);
            let next_is_drift = recover && next_after_legacy.starts_with(PARAMETER_OPEN);
            if let (Some(end), true) = (legacy_end, next_is_call) {
                let segment = &s[..end];
                match parse_function_segment(segment, names, recover, notes, errors) {
                    SegmentResult::Call(call) => calls.push(call),
                    SegmentResult::Undeclared(name) => {
                        if unread.is_none() {
                            unread = Some(name);
                        }
                        raw.push_str(segment);
                    }
                    SegmentResult::Malformed => raw.push_str(segment),
                }
                cursor += lead + end;
                continue;
            }
            if next_is_drift {
                let Some(end) = legacy_end else { break };
                let segment = &s[..end];
                match parse_function_segment(segment, names, recover, notes, errors) {
                    SegmentResult::Call(call) => calls.push(call),
                    SegmentResult::Undeclared(name) => {
                        if unread.is_none() {
                            unread = Some(name);
                        }
                        raw.push_str(segment);
                    }
                    SegmentResult::Malformed => raw.push_str(segment),
                }
                let next = &s[end..];
                if let Some(call) =
                    parse_parameter_as_function(next.trim_start(), names, recover, notes, errors)
                {
                    calls.push(call);
                } else {
                    raw.push_str(next);
                }
                break;
            }
            // One call (or a value that itself contains the call format): parse the
            // whole remaining body structurally, as OutputParser passes
            // `self.buf[:i]` from call_end to `_finish_call`.
            match parse_function_segment(s, names, recover, notes, errors) {
                SegmentResult::Call(call) => calls.push(call),
                SegmentResult::Undeclared(name) => {
                    if unread.is_none() {
                        unread = Some(name);
                    }
                    raw.push_str(s);
                }
                SegmentResult::Malformed => raw.push_str(s),
            }
            break;
        }
        if recover && s.starts_with(PARAMETER_OPEN) {
            if let Some(call) = parse_parameter_as_function(s, names, recover, notes, errors) {
                calls.push(call);
            } else {
                raw.push_str(s);
            }
            break;
        }
        raw.push_str(s);
        break;
    }
    BodyParse { calls, raw, unread }
}

/// Result of reading finished model text.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParsedOutput {
    /// The answer text outside parsed calls (unread/malformed call markup stays
    /// in it, as reference returns such blocks to the client as text).
    pub content: String,
    /// Parsed calls in emission order, with deterministic `call_<n>` ids.
    pub calls: Vec<ToolCall>,
    /// Damaged-JSON argument notes from [`parse_tool_call`].
    pub notes: Vec<String>,
    /// Number of `<tool_call>` blocks that named an undeclared tool (reference `unread`).
    pub unread: usize,
    /// Names written in those unread blocks (reference `unread_names`).
    pub unread_names: Vec<String>,
    /// Parse failures met while reading a block (only when `recover` is off).
    pub errors: Vec<String>,
}

/// Parse finished model text into answer text and calls.
///
/// * `tools` are the declared tools; `declared_only` makes a request with no
///   tools reject every call (Chat Completions / Anthropic); otherwise no
///   declared tools accepts any name with no schema (Responses).
/// * `recover` enables the template-markup recovery branches reference applies
///   on the server: JSON calls inside the wrapper, `<invoke>` dialect calls,
///   a declared tool written as `<parameter=NAME>` with its parameters, a
///   second call in one wrapper, and bare `<function=NAME>` lines.
/// * A closed wrapper is parsed regardless of `finish_reason`; an unclosed
///   wrapper is recovered only on a natural stop (`None` or `"stop"`) and only
///   when its function call is complete. A turn cut by `"length"` keeps the
///   markup as text.
/// * Markup inside a fenced code block or a single-backtick inline span is
///   text. Calls naming an undeclared tool stay text and increment
///   [`ParsedOutput::unread`].
pub fn parse_output(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: Option<&str>,
) -> ParsedOutput {
    let names = ToolNames::new(tools, declared_only);
    let mask = code_mask(text);
    let natural = finish_reason.is_none() || finish_reason == Some("stop");
    let mut out = ParsedOutput::default();
    let mut content = String::new();
    let mut cursor = 0usize;
    let mut call_index = 0usize;
    loop {
        let wrapper = find_outside(text, TOOL_CALL_OPEN, cursor, &mask);
        let bare = if recover && !tools.is_empty() {
            find_bare_function(text, cursor, &mask, &names)
        } else {
            None
        };
        let (position, is_bare) = match (wrapper, bare) {
            (Some(a), Some(b)) => {
                if b < a {
                    (b, true)
                } else {
                    (a, false)
                }
            }
            (Some(a), None) => (a, false),
            (None, Some(b)) => (b, true),
            (None, None) => {
                content.push_str(&text[cursor..]);
                break;
            }
        };
        if is_bare {
            content.push_str(&text[cursor..position]);
            let trimmed_len = content.trim_end_matches(['\n', ' ', '\t']).len();
            content.truncate(trimmed_len);
            let fn_names = function_names_for(&text[position..], &names);
            let Some(end) = function_end(&text[position..], fn_names.as_ref()) else {
                content.push('<');
                cursor = position + 1;
                continue;
            };
            let segment = &text[position..position + end];
            match parse_function_segment(segment, &names, recover, &mut out.notes, &mut out.errors)
            {
                SegmentResult::Call(mut call) => {
                    call_index += 1;
                    call.id = Some(format!("call_{call_index}"));
                    out.calls.push(call);
                }
                SegmentResult::Undeclared(name) => {
                    out.unread += 1;
                    out.unread_names.push(name);
                    content.push_str(segment);
                }
                SegmentResult::Malformed => content.push_str(segment),
            }
            cursor = position + end;
            let after = &text[cursor..];
            let after_trimmed = after.trim_start();
            if after_trimmed.starts_with(TOOL_CALL_CLOSE) {
                cursor += after.len() - after_trimmed.len() + TOOL_CALL_CLOSE.len();
            }
            continue;
        }

        content.push_str(&text[cursor..position]);
        let body_start = position + TOOL_CALL_OPEN.len();
        let raw_rest = &text[body_start..];
        let trimmed = raw_rest.trim_start();
        let mut consumed = 0usize;
        let mut body = "";
        let starts_function = trimmed.starts_with(FUNCTION_OPEN);
        let starts_drift_parameter = recover && trimmed.starts_with(PARAMETER_OPEN);
        if starts_function || starts_drift_parameter {
            let fn_names = if recover && starts_function {
                function_names_for(trimmed, &names)
            } else {
                None
            };
            let mut confirmed_split = false;
            if starts_function {
                if let Some(function_end_pos) = function_end(trimmed, fn_names.as_ref()) {
                    let after = trimmed[function_end_pos..].trim_start();
                    if after.starts_with(TOOL_CALL_OPEN)
                        && after[TOOL_CALL_OPEN.len()..]
                            .trim_start()
                            .starts_with(FUNCTION_OPEN)
                    {
                        let lead = raw_rest.len() - trimmed.len();
                        body = &raw_rest[..lead + function_end_pos];
                        consumed = body_start + lead + function_end_pos;
                        confirmed_split = true;
                    }
                }
            }
            if confirmed_split {
                // body/consumed are set; a following <tool_call><function=...> confirms
                // that this wrapper's closer was omitted.
            } else if let Some(end) = call_end(raw_rest, fn_names.as_ref()) {
                body = &raw_rest[..end];
                consumed = body_start + end + TOOL_CALL_CLOSE.len();
            } else if let Some(end) = raw_rest.find(TOOL_CALL_CLOSE) {
                body = &raw_rest[..end];
                consumed = body_start + end + TOOL_CALL_CLOSE.len();
            } else if natural
                && (function_end(trimmed, fn_names.as_ref()).is_some()
                    || (recover
                        && parse_parameter_as_function(
                            trimmed,
                            &names,
                            recover,
                            &mut Vec::new(),
                            &mut Vec::new(),
                        )
                        .is_some()))
            {
                body = raw_rest;
                consumed = text.len();
            } else {
                content.push_str(TOOL_CALL_OPEN);
                cursor = body_start;
                continue;
            }
        } else if recover && trimmed.starts_with("<invoke") {
            if let Some(end) = invoke_end(raw_rest) {
                let after = &raw_rest[end..];
                let after_trimmed = after.trim_start();
                if after_trimmed.starts_with(TOOL_CALL_CLOSE) {
                    body = &raw_rest[..end];
                    consumed = body_start
                        + end
                        + (after.len() - after_trimmed.len())
                        + TOOL_CALL_CLOSE.len();
                } else if after_trimmed.is_empty() {
                    if natural {
                        body = &raw_rest[..end];
                        consumed = text.len();
                    } else {
                        content.push_str(TOOL_CALL_OPEN);
                        cursor = body_start;
                        continue;
                    }
                } else {
                    body = &raw_rest[..end];
                    consumed = body_start + end;
                }
            } else if let Some(end) = raw_rest.find(TOOL_CALL_CLOSE) {
                body = &raw_rest[..end];
                consumed = body_start + end + TOOL_CALL_CLOSE.len();
            } else {
                content.push_str(TOOL_CALL_OPEN);
                cursor = body_start;
                continue;
            }
        } else if recover && (trimmed.starts_with('{') || strip_json_fence(trimmed).is_some()) {
            if let Some(end) = raw_rest.find(TOOL_CALL_CLOSE) {
                body = &raw_rest[..end];
                consumed = body_start + end + TOOL_CALL_CLOSE.len();
            } else if natural {
                body = raw_rest;
                consumed = text.len();
            } else {
                content.push_str(TOOL_CALL_OPEN);
                cursor = body_start;
                continue;
            }
        } else if let Some(end) = raw_rest.find(TOOL_CALL_CLOSE) {
            body = &raw_rest[..end];
            consumed = body_start + end + TOOL_CALL_CLOSE.len();
        } else {
            content.push_str(TOOL_CALL_OPEN);
            cursor = body_start;
            continue;
        }

        let parsed = parse_wrapped_body(body, &names, recover, &mut out.notes, &mut out.errors);
        if parsed.calls.is_empty() {
            if let Some(name) = parsed.unread {
                out.unread += 1;
                out.unread_names.push(name);
            }
            content.push_str(&text[position..consumed]);
        } else {
            for mut call in parsed.calls {
                call_index += 1;
                call.id = Some(format!("call_{call_index}"));
                out.calls.push(call);
            }
            content.push_str(&parsed.raw);
        }
        cursor = consumed;
    }
    out.content = content;
    out
}

/// Parse a finished Hy4 reply after translating its tagged dialect into the
/// Qwen tool-call spelling. Reference `Hy4OutputParser` feeds the translated
/// text to the same OutputParser rules, so declared-tool/unread handling is
/// identical to [`parse_output`].
pub fn parse_output_hy4(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: Option<&str>,
) -> ParsedOutput {
    let translated = crate::hy4_dialect::translate(text);
    parse_output(&translated, tools, recover, declared_only, finish_reason)
}

/// Parse a finished Ling-3.2 reply after translating its XML call dialect
/// into the Qwen tool-call spelling.
pub fn parse_output_ling32(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: Option<&str>,
) -> ParsedOutput {
    let translated = crate::ling32_dialect::translate(text);
    parse_output(&translated, tools, recover, declared_only, finish_reason)
}

// ------------------------------------------------------------------------------------------------ finalized output for handlers

/// Finished text after tool-call extraction, with the server markers attached.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FinalizedOutput {
    /// Answer text outside parsed call markup. A call cut by the token limit is
    /// removed from the text (reference's streamed `cut_off` behavior).
    pub content: String,
    /// Parsed calls in order (deterministic `call_<n>` ids).
    pub calls: Vec<ToolCall>,
    /// Damaged-JSON argument notes.
    pub notes: Vec<String>,
    /// Count of blocks that named an undeclared tool.
    pub unread: usize,
    /// `reference_rejected_tool_calls` entries, when any were unread.
    pub rejected_tool_calls: Option<Value>,
    /// `reference_unread_tool_markup` marker (`{reason, chars}`), when the text
    /// ends in unreadable or cut-off call markup and declared tools exist.
    pub unread_tool_markup: Option<Value>,
}

/// Parse one finished answer for the HTTP handlers: [`parse_output`] plus the
/// server markers computed from the text the client receives
/// (`reference_rejected_tool_calls`, `reference_unread_tool_markup`). When
/// `finish_reason` is `"length"` and the answer ends in a cut-off call block,
/// the incomplete markup is removed from `content` and the marker is
/// `{"reason":"cut_off","chars":0}` (the call was announced while streaming,
/// so the markup is not part of the answer text).
pub fn finalize_output(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: &str,
) -> FinalizedOutput {
    let mut parsed = parse_output(text, tools, recover, declared_only, Some(finish_reason));
    let declared: Vec<String> = tools.iter().map(|tool| tool.name.clone()).collect();
    let mut rejected_tool_calls = None;
    if !parsed.unread_names.is_empty() {
        rejected_tool_calls = Some(Value::Array(
            parsed
                .unread_names
                .iter()
                .map(|name| rejected_tool_call_entry(name, &declared))
                .collect(),
        ));
    }
    let mut unread_tool_markup = None;
    if !tools.is_empty() {
        if let Some((start, reason)) = dead_markup_tail(&parsed.content) {
            let said: HashSet<String> = parsed.unread_names.iter().cloned().collect();
            let names = markup_names(&parsed.content[start..]);
            if !names.iter().any(|name| said.contains(name)) {
                if reason == "cut_off" && finish_reason == "length" {
                    parsed.content.truncate(start);
                    parsed.content = parsed.content.trim_end().to_string();
                    unread_tool_markup = Some(unread_tool_markup_entry(reason, 0));
                } else {
                    let chars = parsed.content[start..].chars().count();
                    unread_tool_markup = Some(unread_tool_markup_entry(reason, chars));
                }
            }
        }
    }
    FinalizedOutput {
        content: parsed.content,
        calls: parsed.calls,
        notes: parsed.notes,
        unread: parsed.unread,
        rejected_tool_calls,
        unread_tool_markup,
    }
}

/// Parse a finished Inkling-2 reply after translating channel tokens into the
/// Qwen/JSON tool-call spelling.
pub fn parse_output_inkling(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: Option<&str>,
) -> ParsedOutput {
    let translated = crate::inkling_dialect::translate(text);
    parse_output(&translated, tools, recover, declared_only, finish_reason)
}

/// Finalize a finished Inkling-2 reply: translate channel tokens, then apply
/// the same extraction and server markers as [`finalize_output`].
pub fn finalize_output_inkling(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: &str,
) -> FinalizedOutput {
    let translated = crate::inkling_dialect::translate(text);
    finalize_output(&translated, tools, recover, declared_only, finish_reason)
}

/// Output dialect selected for a finished reply. The local serve path does not
/// carry a template family to the handlers, so the tagged markers in the reply
/// determine which translator to apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputDialect {
    Default,
    Hy4,
    Ling32,
    Inkling,
}

/// Detect one of the translated output dialects by its unambiguous markers.
pub fn detect_output_dialect(text: &str) -> OutputDialect {
    if text.contains(":opensource>") {
        OutputDialect::Hy4
    } else if text.contains("<|message_model|>")
        || text.contains("<|content_")
        || text.contains("<|end_message|>")
        || text.contains("<|content_model_end_sampling|>")
    {
        OutputDialect::Inkling
    } else if text.contains("<tool_call>") && text.contains("<arg_key>") {
        OutputDialect::Ling32
    } else {
        OutputDialect::Default
    }
}

/// Parse finished text using the dialect detected by [`detect_output_dialect`].
pub fn parse_output_auto(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: Option<&str>,
) -> ParsedOutput {
    match detect_output_dialect(text) {
        OutputDialect::Default => parse_output(text, tools, recover, declared_only, finish_reason),
        OutputDialect::Hy4 => parse_output_hy4(text, tools, recover, declared_only, finish_reason),
        OutputDialect::Ling32 => {
            parse_output_ling32(text, tools, recover, declared_only, finish_reason)
        }
        OutputDialect::Inkling => {
            parse_output_inkling(text, tools, recover, declared_only, finish_reason)
        }
    }
}

/// Finalize finished text using the dialect detected by [`detect_output_dialect`].
pub fn finalize_output_auto(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: &str,
) -> FinalizedOutput {
    match detect_output_dialect(text) {
        OutputDialect::Default => {
            finalize_output(text, tools, recover, declared_only, finish_reason)
        }
        OutputDialect::Hy4 => {
            finalize_output_hy4(text, tools, recover, declared_only, finish_reason)
        }
        OutputDialect::Ling32 => {
            finalize_output_ling32(text, tools, recover, declared_only, finish_reason)
        }
        OutputDialect::Inkling => {
            finalize_output_inkling(text, tools, recover, declared_only, finish_reason)
        }
    }
}

/// Parse finished text using the tool-call form declared by a chat template,
/// matching the reference `parser_for_template` selection. `Json` forces
/// recovery so a JSON-template call is read even when the caller's global
/// recovery switch is off.
pub fn parse_output_for_template(
    text: &str,
    template_source: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: Option<&str>,
) -> ParsedOutput {
    use crate::template::ToolFormat;
    match crate::template::tool_format(template_source) {
        ToolFormat::Hy4 => parse_output_hy4(text, tools, recover, declared_only, finish_reason),
        ToolFormat::Ling32 => {
            parse_output_ling32(text, tools, recover, declared_only, finish_reason)
        }
        ToolFormat::Inkling2 => {
            parse_output_inkling(text, tools, recover, declared_only, finish_reason)
        }
        ToolFormat::Json => parse_output(text, tools, true, declared_only, finish_reason),
        ToolFormat::Xml | ToolFormat::Dsml | ToolFormat::None | ToolFormat::Other => {
            parse_output(text, tools, recover, declared_only, finish_reason)
        }
    }
}

/// Finalize finished text using the tool-call form declared by a chat template.
pub fn finalize_output_for_template(
    text: &str,
    template_source: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: &str,
) -> FinalizedOutput {
    use crate::template::ToolFormat;
    match crate::template::tool_format(template_source) {
        ToolFormat::Hy4 => finalize_output_hy4(text, tools, recover, declared_only, finish_reason),
        ToolFormat::Ling32 => {
            finalize_output_ling32(text, tools, recover, declared_only, finish_reason)
        }
        ToolFormat::Inkling2 => {
            finalize_output_inkling(text, tools, recover, declared_only, finish_reason)
        }
        ToolFormat::Json => finalize_output(text, tools, true, declared_only, finish_reason),
        ToolFormat::Xml | ToolFormat::Dsml | ToolFormat::None | ToolFormat::Other => {
            finalize_output(text, tools, recover, declared_only, finish_reason)
        }
    }
}

/// Finalize a finished Hy4 reply: translate its tagged dialect, then apply the
/// same tool-call extraction and server markers as [`finalize_output`].
pub fn finalize_output_hy4(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: &str,
) -> FinalizedOutput {
    let translated = crate::hy4_dialect::translate(text);
    finalize_output(&translated, tools, recover, declared_only, finish_reason)
}

/// Finalize a finished Ling-3.2 reply: translate its XML call dialect, then
/// apply the same extraction and server markers as [`finalize_output`].
pub fn finalize_output_ling32(
    text: &str,
    tools: &[ToolDefinition],
    recover: bool,
    declared_only: bool,
    finish_reason: &str,
) -> FinalizedOutput {
    let translated = crate::ling32_dialect::translate(text);
    finalize_output(&translated, tools, recover, declared_only, finish_reason)
}

/// Append one optional server-side tool round to an engine conversation: the
/// model's raw assistant text, then one `tool` message per result. The prompt
/// is rebuilt with the bridge's deterministic ChatML renderer. Used by the
/// injectable MCP loop; without a registry the handlers merely return the
/// model's tool calls to the client.
pub fn append_tool_round(
    request: &mut crate::engine_bridge::EngineRequest,
    assistant_text: &str,
    results: &[ToolResult],
) {
    request.messages.push(crate::engine_bridge::EngineMessage {
        role: "assistant".to_string(),
        content: assistant_text.to_string(),
        tool_call_id: None,
        tool_calls: None,
        reasoning_content: None,
    });
    for result in results {
        request.messages.push(crate::engine_bridge::EngineMessage {
            role: "tool".to_string(),
            content: result.content.clone(),
            tool_call_id: result.call_id.clone(),
            tool_calls: None,
            reasoning_content: None,
        });
    }
    request.prompt = crate::engine_bridge::render_chatml_prompt(&request.messages);
}

// ------------------------------------------------------------------------------------------------ MCP-like registry

fn clean_tool_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "x".to_string()
    } else {
        cleaned
    }
}

fn truncate_chars(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

/// A tool known to the registry: its declared definition, the model-facing
/// name and the MCP server/tool to route to.
#[derive(Debug, Clone, PartialEq)]
pub struct RegisteredTool {
    /// Name offered to the model (`<server>__<tool>` for MCP tools).
    pub model_name: String,
    /// Owning server, `None` for a local tool.
    pub server: Option<String>,
    /// The tool's own name at the server (same as `model_name` for local tools).
    pub remote_name: String,
    /// Definition exposed to the model (its `name` is `model_name`).
    pub definition: ToolDefinition,
}

/// Injected handler: `(server, tool, arguments) -> MCP-like result value`.
/// `server` is `""` for a local tool. A string or plain JSON value returned by
/// the handler is rendered as text; an object with `content` (array),
/// `structuredContent` or `isError` is read like an MCP `tools/call` result.
pub type ToolHandler =
    Box<dyn Fn(&str, &str, &Map<String, Value>) -> Result<Value, String> + Send + Sync>;

/// Offline tool registry and router. No network or process I/O is performed;
/// every call goes through the injected [`ToolHandler`].
pub struct ToolRegistry {
    tools: Vec<RegisteredTool>,
    server_transports: std::collections::HashMap<String, String>,
    server_infos: std::collections::HashMap<String, Value>,
    server_errors: std::collections::HashMap<String, String>,
    handler: Option<ToolHandler>,
    max_result_chars: usize,
    max_rounds: usize,
}

impl fmt::Debug for ToolRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolRegistry")
            .field("tools", &self.tools)
            .field("has_handler", &self.handler.is_some())
            .field("max_result_chars", &self.max_result_chars)
            .field("max_rounds", &self.max_rounds)
            .finish()
    }
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolRegistry {
    /// An empty registry with reference's default result cap (20,000 characters).
    pub fn new() -> Self {
        Self {
            tools: Vec::new(),
            server_transports: std::collections::HashMap::new(),
            server_infos: std::collections::HashMap::new(),
            server_errors: std::collections::HashMap::new(),
            handler: None,
            max_result_chars: DEFAULT_MAX_RESULT_CHARS,
            max_rounds: DEFAULT_MAX_ROUNDS,
        }
    }

    /// Install the injected handler.
    pub fn with_handler(mut self, handler: ToolHandler) -> Self {
        self.handler = Some(handler);
        self
    }

    /// Set the result cap (`0` disables truncation).
    pub fn with_max_result_chars(mut self, max_result_chars: usize) -> Self {
        self.max_result_chars = max_result_chars;
        self
    }

    /// Set the maximum number of model/tool rounds of the optional
    /// server-side MCP tool loop (reference MCP `max_rounds`, default 8).
    pub fn with_max_rounds(mut self, max_rounds: usize) -> Self {
        self.max_rounds = max_rounds.max(1);
        self
    }

    /// Maximum number of model/tool rounds of the optional tool loop.
    pub fn max_rounds(&self) -> usize {
        self.max_rounds
    }

    /// Install/replace the injected handler.
    pub fn set_handler(&mut self, handler: ToolHandler) {
        self.handler = Some(handler);
    }

    /// Register a local tool under its own name. Duplicate names are errors.
    pub fn register(&mut self, definition: ToolDefinition) -> Result<String, ToolError> {
        let name = definition.name.clone();
        if self.tools.iter().any(|tool| tool.model_name == name) {
            return Err(ToolError::InvalidDefinition(format!(
                "duplicate tool name {name:?}"
            )));
        }
        self.tools.push(RegisteredTool {
            model_name: name.clone(),
            server: None,
            remote_name: definition.name.clone(),
            definition,
        });
        Ok(name)
    }

    /// Register a tool from an MCP-like server as `<clean(server)>__<clean(name)>`,
    /// capped at 64 characters with `_2`, `_3`, … suffixes on cleaned-name
    /// collisions, mirroring `McpHub.routes`.
    pub fn register_server_tool(
        &mut self,
        server: &str,
        definition: ToolDefinition,
    ) -> Result<String, ToolError> {
        let remote_name = definition.name.clone();
        let base = format!(
            "{}__{}",
            clean_tool_name(server),
            clean_tool_name(&remote_name)
        );
        let mut name = truncate_chars(&base, 64);
        let mut suffix = 2usize;
        while self.tools.iter().any(|tool| tool.model_name == name) {
            name = format!("{}_{suffix}", truncate_chars(&base, 60));
            suffix += 1;
        }
        let mut definition = definition;
        definition.name = name.clone();
        self.tools.push(RegisteredTool {
            model_name: name.clone(),
            server: Some(server.to_string()),
            remote_name,
            definition,
        });
        Ok(name)
    }

    /// Record the transport used by an MCP server (`stdio` or `http`) for
    /// `/mcp` status display.
    pub fn set_server_transport(&mut self, server: &str, transport: &str) {
        self.server_transports
            .insert(server.to_string(), transport.to_string());
    }

    pub fn server_transport(&self, server: &str) -> Option<&str> {
        self.server_transports.get(server).map(String::as_str)
    }

    pub fn set_server_info(&mut self, server: &str, info: Value) {
        self.server_infos.insert(server.to_string(), info);
    }

    pub fn server_info(&self, server: &str) -> Option<&Value> {
        self.server_infos.get(server)
    }

    pub fn set_server_error(&mut self, server: &str, error: impl Into<String>) {
        self.server_errors.insert(server.to_string(), error.into());
    }

    pub fn server_errors(&self) -> &std::collections::HashMap<String, String> {
        &self.server_errors
    }

    /// Registered tools in registration order.
    pub fn tools(&self) -> &[RegisteredTool] {
        &self.tools
    }

    /// Definitions in registration order (for templates / API conversion).
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.tools
            .iter()
            .map(|tool| tool.definition.clone())
            .collect()
    }

    /// Chat-template tool values.
    pub fn template_tools(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|tool| tool.definition.to_template_value())
            .collect()
    }

    /// OpenAI Chat Completions tool values.
    pub fn openai_tools(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|tool| tool.definition.to_openai_value())
            .collect()
    }

    /// Anthropic Messages tool values.
    pub fn anthropic_tools(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|tool| tool.definition.to_anthropic_value())
            .collect()
    }

    /// Route lookup by model-facing name.
    pub fn route(&self, name: &str) -> Option<&RegisteredTool> {
        self.tools.iter().find(|tool| tool.model_name == name)
    }

    /// Validate and route one call through the injected handler. Unknown
    /// tools, invalid arguments, a missing handler and handler failures all
    /// become error [`ToolResult`]s starting with `error: `.
    pub fn call(&self, call: &ToolCall) -> ToolResult {
        let Some(tool) = self.route(&call.name) else {
            return ToolResult::error(
                call.id.clone(),
                call.name.clone(),
                format!("there is no tool named '{}'", call.name),
            );
        };
        let name = tool.model_name.clone();
        if let Err(error) = validate_arguments(&tool.definition, &call.arguments) {
            return ToolResult::error(call.id.clone(), name, format!("invalid arguments: {error}"));
        }
        let Some(handler) = self.handler.as_ref() else {
            let message = format!("no handler is registered for tool '{name}'");
            return ToolResult::error(call.id.clone(), name, message);
        };
        let server = tool.server.clone().unwrap_or_default();
        let remote = tool.remote_name.clone();
        match handler(&server, &remote, &call.arguments) {
            Ok(value) => {
                let mcp_shaped = value.get("content").is_some_and(Value::is_array)
                    || value.get("structuredContent").is_some_and(|v| !v.is_null())
                    || value.get("isError").is_some();
                let result = if mcp_shaped {
                    value
                } else {
                    let text = match value {
                        Value::String(text) => text,
                        other => python_json_dumps(&other),
                    };
                    json!({"content": [{"type": "text", "text": text}]})
                };
                ToolResult::from_mcp_result(call.id.clone(), name, &result, self.max_result_chars)
            }
            Err(message) => ToolResult::error(call.id.clone(), name, message),
        }
    }

    /// Route several calls in order (parallel calls answered deterministically).
    pub fn call_all(&self, calls: &[ToolCall]) -> Vec<ToolResult> {
        calls.iter().map(|call| self.call(call)).collect()
    }
}

// ------------------------------------------------------------------------------------------------ server-side markers

fn normalized_tool_name(name: &str) -> String {
    name.chars()
        .filter(|ch| !matches!(ch, '_' | '-' | '.' | ' ' | '\t' | '\n' | '\r'))
        .flat_map(char::to_lowercase)
        .collect()
}

fn lcs_len(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut previous = vec![0usize; b.len() + 1];
    let mut current = vec![0usize; b.len() + 1];
    for left in &a {
        for (index, right) in b.iter().enumerate() {
            current[index + 1] = if left == right {
                previous[index] + 1
            } else {
                previous[index + 1].max(current[index])
            };
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b.len()]
}

/// Port of reference `closest_declared`: the declared name an undeclared one
/// comes closest to, for the `reference_rejected_tool_calls` hint. `None` when
/// none is clearly close. (The similarity ratio uses LCS in place of
/// `difflib.SequenceMatcher`; the 0.75 cutoff is the same.)
pub fn closest_declared(name: &str, declared: &[String]) -> Option<String> {
    if name.is_empty() || declared.is_empty() {
        return None;
    }
    let normalized = normalized_tool_name(name);
    let inside: Vec<&String> = declared
        .iter()
        .filter(|candidate| {
            let candidate_norm = normalized_tool_name(candidate);
            !candidate_norm.is_empty()
                && (candidate_norm.contains(&normalized) || normalized.contains(&candidate_norm))
        })
        .collect();
    if inside.len() == 1 {
        return Some(inside[0].clone());
    }
    let lowered = name.to_lowercase();
    let mut best: Option<(&String, f64)> = None;
    for candidate in declared {
        let target = candidate.to_lowercase();
        let matched = lcs_len(&lowered, &target);
        let total = lowered.chars().count() + target.chars().count();
        let ratio = if total == 0 {
            0.0
        } else {
            2.0 * matched as f64 / total as f64
        };
        if ratio >= 0.75 && best.is_none_or(|(_, previous)| ratio > previous) {
            best = Some((candidate, ratio));
        }
    }
    best.map(|(candidate, _)| candidate.clone())
}

fn line_start(text: &str, index: usize) -> bool {
    let head = text[..index].trim_end_matches([' ', '\t']);
    head.is_empty() || head.ends_with('\n')
}

fn last_at_line_start(text: &str, needle: &str) -> Option<usize> {
    let mut found = None;
    let mut position = 0;
    while let Some(rel) = text[position..].find(needle) {
        let index = position + rel;
        if line_start(text, index) {
            found = Some(index);
        }
        position = index + 1;
    }
    found
}

/// Port of reference `dead_markup_tail`: the tool-call markup a reply's text ends
/// in, as `(start offset, "cut_off" | "unreadable")`, or `None` when the text
/// does not end in one.
pub fn dead_markup_tail(text: &str) -> Option<(usize, &'static str)> {
    let s = text.trim_end();
    let mut start: Option<usize> = None;
    let mut reason: Option<&'static str> = None;
    let mut end = s.len();
    loop {
        let part = &s[..end];
        let iw = last_at_line_start(part, TOOL_CALL_OPEN);
        let ib = last_at_line_start(part, FUNCTION_OPEN);
        let bare = ib.is_some_and(|ib| match iw {
            Some(iw) => ib > iw && part[iw..ib].contains(TOOL_CALL_CLOSE),
            None => true,
        });
        let Some(index) = (if bare { ib } else { iw }) else {
            break;
        };
        let body = &part[index..];
        let closer = if bare {
            FUNCTION_CLOSE
        } else {
            TOOL_CALL_CLOSE
        };
        let k = body.find(closer);
        if let Some(k) = k {
            if !body[k + closer.len()..].trim().is_empty() {
                break;
            }
        }
        let closed = k.is_some();
        if reason.is_none() {
            reason = Some(if closed || body.ends_with(FUNCTION_CLOSE) {
                "unreadable"
            } else {
                "cut_off"
            });
        } else if !closed {
            break;
        }
        start = Some(index);
        end = part[..index].trim_end().len();
    }
    let start = start?;
    if s[..start].matches("```").count() % 2 == 1 {
        return None;
    }
    Some((start, reason.unwrap_or("unreadable")))
}

/// Port of reference `markup_names`: names written in `<function=NAME>` openers
/// and JSON `<tool_call>` openers.
pub fn markup_names(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut position = 0;
    while let Some(rel) = text[position..].find(FUNCTION_OPEN) {
        let start = position + rel + FUNCTION_OPEN.len();
        let Some(gt) = text[start..].find('>') else {
            break;
        };
        let raw = &text[start..start + gt];
        if !raw.is_empty() && !raw.contains(['<', '\n']) {
            let name = raw.trim().to_string();
            if !name.is_empty() && !out.contains(&name) {
                out.push(name);
            }
        }
        position = start;
    }
    let mut position = 0;
    while let Some(rel) = text[position..].find(TOOL_CALL_OPEN) {
        let after = text[position + rel + TOOL_CALL_OPEN.len()..].trim_start();
        if let Some(rest) = after.strip_prefix('{') {
            let end = rest.find('}').unwrap_or(rest.len());
            let object = &rest[..end];
            if let Some(name_key) = object.find("\"name\"") {
                let tail = &object[name_key + 6..];
                let tail = tail.trim_start();
                if let Some(tail) = tail.strip_prefix(':') {
                    let tail = tail.trim_start();
                    if let Some(tail) = tail.strip_prefix('"') {
                        let value_end = tail.find(['"', '\\', '\n']).unwrap_or(tail.len());
                        let name = tail[..value_end].trim().to_string();
                        if !name.is_empty() && !out.contains(&name) {
                            out.push(name);
                        }
                    }
                }
            }
        }
        position += rel + TOOL_CALL_OPEN.len();
    }
    out
}

/// One `reference_rejected_tool_calls` entry: `{name, reason:"undeclared"}`
/// plus `closest_declared` when a hint exists.
pub fn rejected_tool_call_entry(name: &str, declared: &[String]) -> Value {
    let mut entry = json!({"name": name, "reason": "undeclared"});
    if let Some(closest) = closest_declared(name, declared) {
        entry["closest_declared"] = json!(closest);
    }
    entry
}

/// One `reference_unread_tool_markup` marker: `{reason, chars}`.
pub fn unread_tool_markup_entry(reason: &str, chars: usize) -> Value {
    json!({"reason": reason, "chars": chars})
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn tool(name: &str, props: Value) -> ToolDefinition {
        ToolDefinition::new(name, "", json!({"type": "object", "properties": props})).unwrap()
    }

    fn args(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_string(), value.clone()))
            .collect()
    }

    #[test]
    fn argument_coercion_matches_bitinf_fixtures() {
        let check = |declared: Value, value: &str, expected: Value| {
            let prop = if declared.is_object() || declared.is_null() {
                declared
            } else {
                json!({"type": declared})
            };
            let schema = tool("f", json!({"p": prop}));
            let body = format!("<function=f><parameter=p>\n{value}\n</parameter></function>");
            let mut notes = Vec::new();
            let call = parse_tool_call(&body, Some(&schema), &mut notes, false).unwrap();
            assert_eq!(call.arguments.get("p"), Some(&expected), "value={value:?}");
        };

        // test_tool_argument_types.py::test_booleans
        for (value, expected) in [
            ("False", json!(false)),
            ("false", json!(false)),
            ("FALSE", json!(false)),
            ("True", json!(true)),
            ("TRUE", json!(true)),
            ("true", json!(true)),
            ("  False\t", json!(false)),
            ("maybe", json!("maybe")),
            ("0", json!(0)),
            ("\"False\"", json!("False")),
        ] {
            check(json!({"type": "boolean"}), value, expected);
        }
        // test_numbers
        for declared in ["integer", "number"] {
            let expected_number = |integer: Value, float: Value| {
                if declared == "integer" {
                    integer
                } else {
                    float
                }
            };
            for (value, expected) in [
                ("10", expected_number(json!(10), json!(10))),
                ("10.0", json!(10.0)),
                ("\"10\"", json!("10")),
                ("1e2", json!(100.0)),
                ("+10", expected_number(json!(10), json!(10.0))),
                ("010", expected_number(json!(10), json!(10.0))),
                ("ten", json!("ten")),
                ("True", json!("True")),
                ("1_000", json!("1_000")),
                ("inf", json!("inf")),
                ("nan", json!("nan")),
                ("+1e999", json!("+1e999")),
            ] {
                check(json!({"type": declared}), value, expected);
            }
        }
        check(json!({"type": "number"}), ".5", json!(0.5));
        check(json!({"type": "integer"}), ".5", json!(".5"));

        // test_nullable_and_union_types
        for declared in [json!(["boolean", "null"]), json!(["null", "boolean"])] {
            for (value, expected) in [
                ("None", Value::Null),
                ("NONE", Value::Null),
                ("null", Value::Null),
                ("False", json!(false)),
                ("maybe", json!("maybe")),
            ] {
                check(declared.clone(), value, expected);
            }
        }
        check(json!({"type": ["integer", "number"]}), "+10", json!(10));
        check(json!({"type": "null"}), "None", Value::Null);

        // test_strings_stay_verbatim
        for declared in [json!("string"), json!(["string"])] {
            for value in [
                "False",
                "True",
                "None",
                "10",
                "\"10\"",
                "{\"a\":1}",
                "  False  ",
                "",
                "quotes \" and \\ tabs\t雪",
                "literal </parameter> and </function></tool_call> text",
            ] {
                check(declared.clone(), value, json!(value));
                check(declared.clone(), value, json!(value));
            }
        }
        check(json!({"type": "string"}), "\nFalse\n", json!("\nFalse\n"));

        // test_untyped_and_structured
        for declared in [json!({}), Value::Null] {
            let prop = if declared.is_null() {
                json!({})
            } else {
                declared
            };
            check(prop, "{\"a\":1}", json!({"a": 1}));
            check(json!({"type": "object"}), "{\"a\":1}", json!({"a": 1}));
            check(json!({"type": "array"}), "[true,2]", json!([true, 2]));
            check(json!({"type": "object"}), "False", json!("False"));
            check(
                json!({"type": "array"}),
                "[True, None]",
                json!([true, Value::Null]),
            );
        }
        check(json!({}), "[1,false,null]", json!([1, false, Value::Null]));
        check(json!({}), "+10", json!("+10"));
        check(json!({}), "maybe", json!("maybe"));

        // test_schemas_without_top_level_type_preserve_python_literals
        let preserve = |prop: Value, value: &str| {
            let schema = tool("f", json!({"p": prop}));
            let body = format!("<function=f><parameter=p>\n{value}\n</parameter></function>");
            let mut notes = Vec::new();
            let call = parse_tool_call(&body, Some(&schema), &mut notes, false).unwrap();
            assert_eq!(
                call.arguments.get("p"),
                Some(&json!(value)),
                "value={value:?}"
            );
        };
        preserve(json!({"enum": ["None", "Low", "High"]}), "None");
        preserve(json!({"enum": ["True", "False"]}), "False");
        preserve(json!({"const": "True"}), "True");
        preserve(
            json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            "False",
        );
        preserve(
            json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            "None",
        );
        preserve(
            json!({"oneOf": [{"type": "string"}, {"type": "boolean"}]}),
            "True",
        );
        preserve(json!({"$ref": "#/$defs/Level"}), "None");
        preserve(json!({"description": "A level"}), "False");
        preserve(json!({"type": null}), "True");
        preserve(json!({"type": []}), "True");
        preserve(json!({"type": ""}), "True");
        check(json!({"enum": [true, false]}), "false", json!(false));
        check(
            json!({"anyOf": [{"type": "object"}, {"type": "null"}]}),
            "{\"a\":1}",
            json!({"a": 1}),
        );

        // test_vehicle_call_and_multiple_calls
        let lock = tool(
            "lockDoors",
            json!({"unlock": {"type": "boolean"}, "door": {"type": "array"}, "note": {"type": "string"}}),
        );
        let body = "<function=lockDoors><parameter=unlock>False</parameter><parameter=door>[\"driver\"]</parameter><parameter=note>True</parameter></function>";
        let mut notes = Vec::new();
        assert_eq!(
            parse_tool_call(body, Some(&lock), &mut notes, false)
                .unwrap()
                .arguments,
            args(&[
                ("unlock", json!(false)),
                ("door", json!(["driver"])),
                ("note", json!("True")),
            ])
        );
        let calls = parse_output(
            &format!("<tool_call>{body}</tool_call>").repeat(2),
            &[lock],
            false,
            true,
            Some("stop"),
        );
        assert_eq!(calls.calls.len(), 2);
        assert_eq!(calls.calls[0].arguments, calls.calls[1].arguments);
        assert_eq!(calls.calls[0].id.as_deref(), Some("call_1"));
        assert_eq!(calls.calls[1].id.as_deref(), Some("call_2"));
    }

    #[test]
    fn lenient_json_and_cut_arguments_match_bitinf_fixtures() {
        assert_eq!(
            lenient_json("[{'content': 'a', 'status': 'pending'}]").unwrap(),
            json!([{"content": "a", "status": "pending"}])
        );
        assert_eq!(
            lenient_json("[{\"content\": \"a\", \"status\": \"pending\"},").unwrap(),
            json!([{"content": "a", "status": "pending"}])
        );
        assert_eq!(
            lenient_json("[True, None]").unwrap(),
            json!([true, Value::Null])
        );
        assert_eq!(lenient_json("```json\n[1, 2]\n```").unwrap(), json!([1, 2]));
        assert!(lenient_json("not json").is_err());
        assert!(lenient_json("[1] trailing").is_err());
        assert_eq!(
            lenient_json(
                "[{\"content\": \"Init git repo with LFS\", \"status\": \"in_progress\", \"pending\": false, \"completed\": false}, {\"content\": \"Write Blender build script\", \"status\": \"pending\", \"in_progress\", \"pending\": false, \"completed\": false}]"
            )
            .unwrap(),
            json!([
                {"content": "Init git repo with LFS", "status": "in_progress", "pending": false, "completed": false},
                {"content": "Write Blender build script", "status": "pending", "pending": false, "completed": false}
            ])
        );

        let cut_text = "\"\"\"core.lease_audit: audit leases.\n\nCovers:\n    a   b.py:1\nSecond line cut mid-sen";
        let cut = "{\"path\":\"core/lease_audit.py\",\"content\":\"\\\"\\\"\\\"core.lease_audit: audit leases.\\n\\nCovers:\\n    a   b.py:1\\nSecond line cut mid-sen";
        let cases: Vec<(&str, Value)> = vec![
            (
                cut,
                json!({"path": "core/lease_audit.py", "content": cut_text}),
            ),
            (
                "{\"path\":\"a.py\",\"content\":\"x\"",
                json!({"path": "a.py", "content": "x"}),
            ),
            ("{\"path\":\"a.py\",\"con", json!({"path": "a.py"})),
            (
                "{\"path\":\"a.py\",\"content\":\"b\\",
                json!({"path": "a.py", "content": "b"}),
            ),
            (
                "{\"path\":\"a.py\",\"content\":\"b\\u00",
                json!({"path": "a.py", "content": "b"}),
            ),
            ("{\"c\":\"caf\\u00e9 \\u00e", json!({"c": "café "})),
            (
                "{\"path\":\"a.py\",\"start_line\":12",
                json!({"path": "a.py"}),
            ),
            (
                "{\"path\":\"a.py\",\"n\":12,\"content\":\"c",
                json!({"path": "a.py", "n": 12, "content": "c"}),
            ),
            (
                "{\"a\":{\"b\":\"c\"},\"d\":\"e",
                json!({"a": {"b": "c"}, "d": "e"}),
            ),
            ("{\"a\":{\"b\":\"c", json!({})),
            (
                "{'path': 'a.py', 'content': 'x",
                json!({"path": "a.py", "content": "x"}),
            ),
        ];
        for (raw, want) in cases {
            assert_eq!(
                Value::Object(cut_arguments(raw).unwrap()),
                want,
                "raw={raw:?}"
            );
            assert_eq!(Value::Object(tool_arguments(Some(&json!(raw)), None)), want);
        }
        assert_eq!(
            cut_arguments("{").unwrap(),
            Map::new(),
            "a lone brace has no members"
        );
        assert!(cut_arguments("{cut").is_none());
        assert!(cut_arguments("prose").is_none());
        assert!(cut_arguments("[1, 2]").is_none());

        // A tool that really declares `arguments` keeps the old form.
        let declared: HashSet<String> = ["arguments".to_string()].into_iter().collect();
        assert_eq!(
            tool_arguments(Some(&json!("{\"a\": \"b")), Some(&declared)),
            args(&[("arguments", json!("{\"a\": \"b"))])
        );
        assert_eq!(
            tool_arguments(Some(&json!("{\"a\": \"b")), None),
            args(&[("a", json!("b"))])
        );
        // Valid JSON objects, parsed objects, prose, lists and numbers keep old behavior.
        for raw in [
            json!("{\"path\": \"core/a.py\", \"content\": \"x\\ny\"}"),
            json!("{}"),
            json!("{\"a\": 1, \"b\": [1, 2], \"c\": {\"d\": null}}"),
            json!("{\"arguments\": \"{\\\"path\\\": \\\"a\\\"}\"}"),
        ] {
            let parsed: Value = serde_json::from_str(raw.as_str().unwrap()).unwrap();
            let expected = parsed.as_object().unwrap().clone();
            assert_eq!(tool_arguments(Some(&raw), None), expected);
            assert_eq!(tool_arguments(Some(&parsed), None), expected);
        }
        for raw in [
            json!("path=core/x.py"),
            json!("[1, 2]"),
            json!("12"),
            json!("null"),
            json!("\"text\""),
            json!("true"),
        ] {
            let text = raw.as_str().unwrap();
            assert_eq!(
                tool_arguments(Some(&raw), None),
                args(&[("arguments", json!(text))]),
                "raw={raw:?}"
            );
        }
        for raw in [
            json!("{cut"),
            json!("{malformed_json"),
            json!("{ x: 1"),
            json!("{1}"),
            json!("["),
        ] {
            let text = raw.as_str().unwrap();
            assert_eq!(
                tool_arguments(Some(&raw), None),
                args(&[("arguments", json!(text))]),
                "raw={raw:?}"
            );
        }
        assert_eq!(tool_arguments(None, None), Map::new());
        assert_eq!(tool_arguments(Some(&json!("   ")), None), Map::new());
        assert_eq!(
            tool_arguments(Some(&json!([1])), None),
            args(&[("arguments", json!("[1]"))])
        );
        assert_eq!(
            tool_arguments(Some(&json!(5)), None),
            args(&[("arguments", json!("5"))])
        );
    }

    fn qwen(name: &str, params: &[(&str, &str)]) -> String {
        let body: String = params
            .iter()
            .map(|(key, value)| format!("<parameter={key}>\n{value}\n</parameter>\n"))
            .collect();
        format!("<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
    }

    fn call_pairs(output: &ParsedOutput) -> Vec<(String, Value)> {
        output
            .calls
            .iter()
            .map(|call| (call.name.clone(), Value::Object(call.arguments.clone())))
            .collect()
    }

    #[test]
    fn parses_parallel_calls_and_unclosed_wrappers() {
        let tools = vec![
            tool("read", json!({"path": {"type": "string"}})),
            tool(
                "write",
                json!({"path": {"type": "string"}, "content": {"type": "string"}}),
            ),
        ];
        let text = "Reading all three.\n\n".to_string()
            + &qwen("read", &[("path", "a.txt")])
            + "\n"
            + &qwen("read", &[("path", "b.txt")]);
        let output = parse_output(&text, &tools, false, true, Some("stop"));
        assert_eq!(
            call_pairs(&output),
            vec![
                ("read".to_string(), json!({"path": "a.txt"})),
                ("read".to_string(), json!({"path": "b.txt"})),
            ]
        );
        assert_eq!(output.content.trim(), "Reading all three.");
        assert_eq!(output.unread, 0);

        let read = "<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>";
        let write = "<function=write>\n<parameter=path>\nb.py\n</parameter>\n<parameter=content>\nx = 1\n</parameter>\n</function>";
        let closed =
            format!("<tool_call>\n{read}\n</tool_call>\n<tool_call>\n{write}\n</tool_call>");
        let output = parse_output(&closed, &tools, false, true, Some("stop"));
        assert_eq!(
            call_pairs(&output),
            vec![
                ("read".to_string(), json!({"path": "a.py"})),
                (
                    "write".to_string(),
                    json!({"path": "b.py", "content": "x = 1"})
                ),
            ]
        );
        assert!(output.content.trim().is_empty());

        // A second call confirms an omitted wrapper closer.
        let unclosed_then_second =
            format!("<tool_call>\n{read}\n<tool_call>\n{write}\n</tool_call>");
        let output = parse_output(&unclosed_then_second, &tools, false, true, Some("stop"));
        assert_eq!(output.calls.len(), 2);

        // Omitted wrapper closer recovers only on a natural stop.
        let omitted = format!("<tool_call>\n{read}");
        for (finish, want_calls) in [
            (None, 1),
            (Some("stop"), 1),
            (Some("length"), 0),
            (Some("cancel"), 0),
            (Some("disconnect"), 0),
        ] {
            let output = parse_output(&omitted, &tools, false, true, finish);
            assert_eq!(output.calls.len(), want_calls, "finish={finish:?}");
            if want_calls == 0 {
                assert_eq!(output.content, omitted);
            }
        }

        // A value holding the call tags still ends at the call's own closer.
        let value = "a </function> and a <tool_call> in a string";
        let call = format!(
            "<tool_call>\n<function=write>\n<parameter=path>\nc.py\n</parameter>\n<parameter=content>\n{value}\n</parameter>\n</function>\n</tool_call>"
        );
        let output = parse_output(&call, &tools, false, true, Some("stop"));
        assert_eq!(
            call_pairs(&output),
            vec![(
                "write".to_string(),
                json!({"path": "c.py", "content": value})
            )]
        );
    }

    #[test]
    fn recovers_damaged_json_arguments() {
        let todos = tool("todo_write", json!({"todos": {"type": "array"}}));
        let todo_ok = "[{\"content\": \"Generate lorem ipsum page texture atlas (PIL) + inspect\", \"status\": \"in_progress\"}, {\"content\": \"Blender script: book geometry + materials\", \"status\": \"pending\"}]";
        let body =
            format!("<function=todo_write><parameter=todos>\n{todo_ok}\n</parameter></function>");
        let mut notes = Vec::new();
        let call = parse_tool_call(&body, Some(&todos), &mut notes, false).unwrap();
        assert_eq!(
            call.arguments["todos"],
            serde_json::from_str::<Value>(todo_ok).unwrap()
        );
        assert!(notes.is_empty());

        let body =
            "<function=todo_write><parameter=todos>\n[{'content': 'a', 'status': 'pending'}]\n</parameter></function>";
        let mut notes = Vec::new();
        let call = parse_tool_call(body, Some(&todos), &mut notes, false).unwrap();
        assert_eq!(
            call.arguments["todos"],
            json!([{"content": "a", "status": "pending"}])
        );
        assert_eq!(notes.len(), 1);

        let body = "<function=todo_write><parameter=todos>\n[{\"content\": \"a\", \"status\": \"pending\"},\n</parameter></function>";
        let mut notes = Vec::new();
        let call = parse_tool_call(body, Some(&todos), &mut notes, false).unwrap();
        assert_eq!(
            call.arguments["todos"],
            json!([{"content": "a", "status": "pending"}])
        );
        assert_eq!(notes.len(), 1);

        // A JSON string of the array is decoded as the array.
        let body = format!(
            "<function=todo_write><parameter=todos>\n{}\n</parameter></function>",
            serde_json::to_string(todo_ok).unwrap()
        );
        let mut notes = Vec::new();
        let call = parse_tool_call(&body, Some(&todos), &mut notes, false).unwrap();
        assert_eq!(
            call.arguments["todos"],
            serde_json::from_str::<Value>(todo_ok).unwrap()
        );
        assert!(notes.is_empty());

        let body = "<function=todo_write><parameter=todos>\nbuy milk\n</parameter></function>";
        let mut notes = Vec::new();
        let call = parse_tool_call(body, Some(&todos), &mut notes, false).unwrap();
        assert_eq!(call.arguments["todos"], json!("buy milk"));

        // Typed scalars, Python booleans and null placeholders.
        let command = tool(
            "run_command",
            json!({
                "command": {"type": "string"},
                "timeout": {"type": "integer"},
                "dry_run": {"type": "boolean"}
            }),
        );
        let body = "<function=run_command>\n<parameter=command>\nmake\n</parameter><parameter=dry_run>\nFalse\n</parameter><parameter=timeout>\nNone\n</parameter></function>";
        let mut notes = Vec::new();
        let call = parse_tool_call(body, Some(&command), &mut notes, false).unwrap();
        assert_eq!(
            call.arguments,
            args(&[("command", json!("make")), ("dry_run", json!(false))])
        );
        let body = "<function=run_command>\n<parameter=command>\nmake -j8\n</parameter><parameter=timeout>\n30\n</parameter></function>";
        let call = parse_tool_call(body, Some(&command), &mut notes, false).unwrap();
        assert_eq!(call.arguments["timeout"], json!(30));

        // A non-string parameter written twice keeps the later value.
        let body = "<function=todo_write>\n<parameter=todos>\n[{\"content\": \"draft\"}]\n</parameter>\n<parameter=todos>\n[{\"content\": \"final\"}]\n</parameter>\n</function>";
        let call = parse_tool_call(body, Some(&todos), &mut notes, false).unwrap();
        assert_eq!(call.arguments["todos"], json!([{"content": "final"}]));

        // JSON-in-wrapper and a JSON object as the function body (recover on).
        let write = tool(
            "write",
            json!({"path": {"type": "string"}, "content": {"type": "string"}}),
        );
        let json_wrapped = "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"a.md\", \"content\": \"hi\"}}\n</tool_call>";
        let output = parse_output(
            json_wrapped,
            std::slice::from_ref(&write),
            true,
            true,
            Some("stop"),
        );
        assert_eq!(
            call_pairs(&output),
            vec![(
                "write".to_string(),
                json!({"path": "a.md", "content": "hi"})
            )]
        );
        let json_body = "<function=bash>{\"command\": \"ls\", \"timeout\": 5}</function>";
        let bash = tool(
            "bash",
            json!({"command": {"type": "string"}, "timeout": {"type": "integer"}}),
        );
        let mut notes = Vec::new();
        assert_eq!(
            parse_tool_call(json_body, Some(&bash), &mut notes, true)
                .unwrap()
                .arguments,
            args(&[("command", json!("ls")), ("timeout", json!(5))])
        );
        let mut notes = Vec::new();
        assert_eq!(
            parse_tool_call(json_body, Some(&bash), &mut notes, false)
                .unwrap()
                .arguments,
            Map::new()
        );

        // <arguments> JSON body and the `arguments` unwrap.
        let body = "<function=write><arguments>{\"path\":\"a.md\",\"content\":\"hi\"}</arguments></function>";
        let mut notes = Vec::new();
        assert_eq!(
            parse_tool_call(body, Some(&write), &mut notes, true)
                .unwrap()
                .arguments,
            args(&[("path", json!("a.md")), ("content", json!("hi"))])
        );
        let body = "<function=write><parameter=arguments>\n{\"path\": \"a.md\", \"content\": \"hi\"}\n</parameter></function>";
        let mut notes = Vec::new();
        assert_eq!(
            parse_tool_call(body, Some(&write), &mut notes, true)
                .unwrap()
                .arguments,
            args(&[("path", json!("a.md")), ("content", json!("hi"))])
        );

        // No readable parameter is an error under recovery.
        let mut notes = Vec::new();
        let error = parse_tool_call("<function=f><parameter=</function>", None, &mut notes, true)
            .unwrap_err();
        assert!(error.to_string().contains("no readable parameter"));
        let error = parse_tool_call("not a call", None, &mut notes, false).unwrap_err();
        assert!(error.to_string().starts_with("malformed tool call:"));
    }

    #[test]
    fn values_holding_call_markup_stay_exact() {
        let write = tool(
            "write",
            json!({"path": {"type": "string"}, "content": {"type": "string"}}),
        );
        let quoted = "<tool_call>\n<function=write>\n<parameter=path>\nx.txt\n</parameter>\n</function>\n</tool_call>";
        let values = [
            format!("example transcript:\n{quoted}\nafter block"),
            format!("example transcript:\n{quoted}"),
            format!("python3 - <<'PY'\nprint('''{quoted}''')\nPY"),
            "head part\n</parameter>\n<parameter=content>\ntail part".to_string(),
            "A call starts with `<function=NAME>` and its parameters follow.".to_string(),
            "opener = \"<function=\"\n".to_string(),
        ];
        for value in &values {
            let body = format!(
                "<function=write>\n<parameter=path>\nprobe.txt\n</parameter>\n<parameter=content>\n{value}\n</parameter>\n</function>"
            );
            let mut notes = Vec::new();
            let call = parse_tool_call(&body, Some(&write), &mut notes, false).unwrap();
            assert_eq!(
                call.arguments,
                args(&[("path", json!("probe.txt")), ("content", json!(value))]),
                "value={value:?}"
            );
        }

        // Closing tags inside a file value are value text (#4701).
        let close_doc = "# Tool calls\n\nThe closing tags, in order:\n\n</parameter>\n</function>\n</tool_call>\n\nNothing may follow the last one.";
        let text = format!(
            "I will save the doc.\n\n<tool_call>\n<function=write>\n<parameter=path>\nTOOLS.md\n</parameter>\n<parameter=content>\n{close_doc}\n</parameter>\n</function>\n</tool_call>"
        );
        let output = parse_output(
            &text,
            std::slice::from_ref(&write),
            false,
            true,
            Some("stop"),
        );
        assert_eq!(output.content.trim(), "I will save the doc.");
        assert_eq!(
            call_pairs(&output),
            vec![(
                "write".to_string(),
                json!({"path": "TOOLS.md", "content": close_doc})
            )]
        );

        // Omitted </function> before the wrapper closer still reads.
        let text = "<tool_call>\n<function=write>\n<parameter=path>\nout.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</tool_call>";
        let output = parse_output(text, &[write], true, true, Some("stop"));
        assert_eq!(
            call_pairs(&output),
            vec![(
                "write".to_string(),
                json!({"path": "out.txt", "content": "hello"})
            )]
        );
    }

    #[test]
    fn recovers_invoke_and_bare_function_dialects() {
        let bash = ToolDefinition::new(
            "Bash",
            "",
            json!({"type": "object", "properties": {
                "command": {"type": "string"},
                "description": {"type": "string"},
                "timeout": {"type": "integer"}
            }, "required": ["command"]}),
        )
        .unwrap();
        let read = tool("Read", json!({"file_path": {"type": "string"}}));
        let tools = vec![bash.clone(), read.clone()];

        let reply = "Waiting for the bu<tool_call>\n<invoke name=\"Bash\">\n<parameter name=\"command\">sleep 1; tail -3 \"build.log\"</parameter>\n<parameter name=\"description\">peek build progress</parameter>\n</invoke>";
        for finish in [None, Some("stop")] {
            let output = parse_output(reply, &tools, true, true, finish);
            assert_eq!(
                call_pairs(&output),
                vec![(
                    "Bash".to_string(),
                    json!({"command": "sleep 1; tail -3 \"build.log\"", "description": "peek build progress"})
                )]
            );
            assert_eq!(output.content, "Waiting for the bu");
            assert_eq!(output.calls[0].id.as_deref(), Some("call_1"));
        }
        // A cut invoke stays text.
        let cut = "<tool_call>\n<invoke name=\"Bash\">\n<parameter name=\"command\">sleep 1; tail";
        let output = parse_output(cut, &tools, true, true, Some("length"));
        assert!(output.calls.is_empty());
        assert_eq!(output.content, cut);

        // Explicit closer and a following call.
        let raw = "<tool_call>\n<invoke name=\"Read\">\n<parameter name=\"file_path\">/a</parameter>\n</invoke>\n</tool_call>\n<tool_call>\n<invoke name=\"Bash\">\n<parameter name=\"command\">ls</parameter>\n<parameter name=\"timeout\">5</parameter>\n</invoke>\n</tool_call>";
        let output = parse_output(raw, &tools, true, true, Some("stop"));
        assert_eq!(
            call_pairs(&output),
            vec![
                ("Read".to_string(), json!({"file_path": "/a"})),
                ("Bash".to_string(), json!({"command": "ls", "timeout": 5})),
            ]
        );
        assert!(output.content.trim().is_empty());

        // A value may hold the dialect tags.
        let value = "echo \"</parameter> and </invoke> and <parameter name=x>\"";
        let raw = format!(
            "<tool_call>\n<invoke name=\"Bash\">\n<parameter name=\"command\">{value}</parameter>\n</invoke>\n</tool_call>"
        );
        let output = parse_output(&raw, &tools, true, true, Some("stop"));
        assert_eq!(
            call_pairs(&output),
            vec![("Bash".to_string(), json!({"command": value}))]
        );

        // Undeclared, prose/code and recovery-off stay text.
        let undeclared = "<tool_call>\n<invoke name=\"TaskCreate\">\n<parameter name=\"subject\">x</parameter>\n</invoke>\n</tool_call>";
        let output = parse_output(undeclared, &tools, true, true, Some("stop"));
        assert!(output.calls.is_empty());
        assert_eq!(output.content, undeclared);
        assert_eq!(output.unread, 1);
        assert_eq!(output.unread_names, vec!["TaskCreate".to_string()]);
        let quoted = "Write <invoke name=\"Bash\"> to call it.";
        let output = parse_output(quoted, &tools, true, true, Some("stop"));
        assert!(output.calls.is_empty());
        assert_eq!(output.content, quoted);
        let output = parse_output(reply, &tools, false, true, Some("stop"));
        assert!(output.calls.is_empty());
        assert!(output.content.contains("<invoke"));

        // Drift: bare <function=write> line and <parameter=write> as the opener.
        let write = tool(
            "write",
            json!({"path": {"type": "string"}, "content": {"type": "string"}}),
        );
        let pw = "<parameter=path>\na.md\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>";
        let bare = format!("Writing it now.\n\n<function=write>\n{pw}");
        let output = parse_output(
            &bare,
            std::slice::from_ref(&write),
            true,
            true,
            Some("stop"),
        );
        assert_eq!(output.content.trim(), "Writing it now.");
        assert_eq!(
            call_pairs(&output),
            vec![(
                "write".to_string(),
                json!({"path": "a.md", "content": "hi"})
            )]
        );
        let drift = format!("<tool_call>\n<parameter=write>\n{pw}\n</tool_call>");
        let output = parse_output(
            &drift,
            std::slice::from_ref(&write),
            true,
            true,
            Some("stop"),
        );
        assert_eq!(
            call_pairs(&output),
            vec![(
                "write".to_string(),
                json!({"path": "a.md", "content": "hi"})
            )]
        );
        let batch = format!(
            "<tool_call>\n<function=write>\n{pw}\n<function=write>\n{}\n</tool_call>",
            pw.replace("a.md", "b.md")
        );
        let output = parse_output(
            &batch,
            std::slice::from_ref(&write),
            true,
            true,
            Some("stop"),
        );
        assert_eq!(
            call_pairs(&output),
            vec![
                (
                    "write".to_string(),
                    json!({"path": "a.md", "content": "hi"})
                ),
                (
                    "write".to_string(),
                    json!({"path": "b.md", "content": "hi"})
                ),
            ]
        );
    }

    #[test]
    fn filters_undeclared_tools_resolves_aliases_and_skips_code() {
        let tools = vec![
            tool("functions.exec", json!({"input": {"type": "string"}})),
            tool("shell", json!({"cmd": {"type": "string"}})),
            tool("ns.web_search", json!({"q": {"type": "string"}})),
            tool("mcp__files.read", json!({"path": {"type": "string"}})),
        ];
        let call = |name: &str, param: &str, value: &str| {
            format!("<tool_call>\n<function={name}>\n<parameter={param}>\n{value}\n</parameter>\n</function>\n</tool_call>")
        };

        let raw = call("get_indicators", "symbol", "600076");
        let output = parse_output(
            &format!("I will check.\n{raw}"),
            &tools,
            false,
            true,
            Some("stop"),
        );
        assert!(output.calls.is_empty());
        assert_eq!(output.content, format!("I will check.\n{raw}"));
        assert_eq!(output.unread, 1);
        assert_eq!(output.unread_names, vec!["get_indicators".to_string()]);

        // A declared call after an undeclared one is still a call.
        let input = format!("{raw}\n{}", call("shell", "cmd", "ls"));
        let output = parse_output(&input, &tools, false, true, Some("stop"));
        assert_eq!(
            call_pairs(&output),
            vec![("shell".to_string(), json!({"cmd": "ls"}))]
        );
        assert!(output.content.contains("get_indicators"));

        // The Responses spelling of a namespace tool resolves to the declared name.
        let output = parse_output(
            &call("ns__web_search", "q", "x"),
            &tools,
            false,
            true,
            Some("stop"),
        );
        assert_eq!(
            call_pairs(&output),
            vec![("ns.web_search".to_string(), json!({"q": "x"}))]
        );
        // An MCP tool reached with the namespace__member / bare member spelling.
        let output = parse_output(
            &call("mcp__files__read", "path", "123"),
            &tools,
            false,
            true,
            Some("stop"),
        );
        assert_eq!(
            call_pairs(&output),
            vec![("mcp__files.read".to_string(), json!({"path": "123"}))]
        );
        // A padded declared alias keeps the schema and its name.
        let padded = call(" mcp__files__read ", "path", "123");
        let output = parse_output(&padded, &tools, true, true, Some("stop"));
        assert_eq!(
            call_pairs(&output),
            vec![("mcp__files.read".to_string(), json!({"path": "123"}))]
        );
        // An ambiguous alias is not guessed.
        let ambiguous = vec![
            ToolDefinition::new("a.b__c", "", json!({"type": "object"})).unwrap(),
            ToolDefinition::new("a__b.c", "", json!({"type": "object"})).unwrap(),
        ];
        let text = call("a__b__c", "q", "1");
        let output = parse_output(&text, &ambiguous, true, true, Some("stop"));
        assert!(output.calls.is_empty());
        assert_eq!(output.content, text);

        // No tools declared: only the Responses-style request accepts a call.
        let raw = call("search", "q", "2+2");
        let output = parse_output(&raw, &[], false, true, Some("stop"));
        assert!(output.calls.is_empty());
        assert_eq!(output.content, raw);
        assert_eq!(output.unread, 1);
        let output = parse_output(&raw, &[], false, false, Some("stop"));
        assert_eq!(
            call_pairs(&output),
            vec![("search".to_string(), json!({"q": "2+2"}))]
        );

        // Calls inside fences or inline code are quotes, not calls.
        let fenced = format!("Example:\n```\n{raw}\n```");
        let output = parse_output(&fenced, &tools, true, true, Some("stop"));
        assert!(output.calls.is_empty());
        assert_eq!(output.content, fenced);
        let inline = format!("Use `{raw}` in docs.");
        let output = parse_output(&inline, &tools, true, true, Some("stop"));
        assert!(output.calls.is_empty());
        assert_eq!(output.content, inline);

        // Padded unknown names are not counted as unread (reference _finish_call).
        let padded_unknown = "<tool_call><function= missing ></function></tool_call>";
        let output = parse_output(padded_unknown, &tools, true, true, Some("stop"));
        assert!(output.calls.is_empty());
        assert_eq!(output.content, padded_unknown);
        assert_eq!(output.unread, 0);
    }

    #[test]
    fn structured_output_validation_and_error_envelopes() {
        let schema = json!({
            "type": "object",
            "properties": {
                "title": {"type": "string", "minLength": 1},
                "count": {"type": "integer", "minimum": 1, "maximum": 5},
                "boxes": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"duration": {"type": "integer", "maximum": 15000}},
                    "required": ["duration"],
                    "additionalProperties": false
                }}
            },
            "required": ["title", "count", "boxes"],
            "additionalProperties": false
        });
        let response_format = json!({
            "type": "json_schema",
            "json_schema": {"name": "h3_story", "strict": true, "schema": schema}
        });
        let messages = vec![
            json!({"role": "system", "content": "Write a film plan."}),
            json!({"role": "user", "content": "Photobooth."}),
        ];
        let (prepared, format) =
            prepare_structured_format(Some(&response_format), &messages, false).unwrap();
        let format = format.unwrap();
        assert!(prepared[0]["content"]
            .as_str()
            .unwrap()
            .contains("OUTPUT FORMAT REQUIREMENT"));
        let (with_tools, _) =
            prepare_structured_format(Some(&response_format), &messages, true).unwrap();
        assert!(with_tools[0]["content"]
            .as_str()
            .unwrap()
            .contains("This applies only to your final answer"));

        let good = r#"{"title":"Photobooth","count":1,"boxes":[{"duration":15000}]}"#;
        // The template slice's canonical JSON sorts object keys (serde_json Map order).
        let canonical = r#"{"boxes":[{"duration":15000}],"count":1,"title":"Photobooth"}"#;
        let fenced = format!("```json\n{good}\n```");
        assert_eq!(
            validate_structured_output(&format, &fenced, "stop").unwrap(),
            canonical
        );
        assert_eq!(
            parse_structured_output(&format, good, "stop").unwrap(),
            serde_json::from_str::<Value>(good).unwrap()
        );
        let prose = format!("Here it is: {good} - done");
        assert_eq!(
            validate_structured_output(&format, &prose, "stop").unwrap(),
            canonical
        );

        let incomplete = validate_structured_output(&format, good, "length").unwrap_err();
        assert!(incomplete.0.contains("finish_reason=length"));
        let envelope = structured_output_error_envelope(&incomplete.0);
        assert_eq!(envelope["error"]["type"], "structured_output_failed");
        assert_eq!(envelope["error"]["code"], "structured_output_failed");
        assert_eq!(envelope["error"]["message"], incomplete.0);

        let missing = r#"{"title":"Only a title"}"#;
        let error = validate_structured_output(&format, missing, "stop").unwrap_err();
        assert!(error.0.contains("missing required property"));
        let extra = r#"{"title":"x","count":1,"boxes":[{"duration":1}],"extra":true}"#;
        let error = validate_structured_output(&format, extra, "stop").unwrap_err();
        assert!(error.0.contains("additional property"));
        let wrong_type = r#"{"title":"x","count":1,"boxes":[{"duration":"15000"}]}"#;
        let error = validate_structured_output(&format, wrong_type, "stop").unwrap_err();
        assert!(error.0.contains("not of type"));
        let too_small = r#"{"title":"x","count":0,"boxes":[]}"#;
        let error = validate_structured_output(&format, too_small, "stop").unwrap_err();
        assert!(error.0.contains("below minimum"));
        let array_root = format!("[{good}]");
        let error = validate_structured_output(&format, &array_root, "stop").unwrap_err();
        assert!(error.0.contains("not a JSON object"));
        let no_json = validate_structured_output(&format, "no json at all", "stop").unwrap_err();
        assert!(no_json.0.contains("did not return valid JSON"));

        // json_object needs only one JSON object; LaTeX repair is opt-in.
        let object_format = json!({"type": "json_object"});
        let (_, json_object) =
            prepare_structured_format(Some(&object_format), &messages, false).unwrap();
        let json_object = json_object.unwrap();
        assert_eq!(
            validate_structured_output(&json_object, r#"{"answer":4}"#, "stop").unwrap(),
            r#"{"answer":4}"#
        );
        assert!(validate_structured_output(&json_object, "[]", "stop").is_err());
        let bad = r#"{"answer":"the angle \alpha and \gamma_0"}"#;
        assert!(validate_structured_output(&json_object, bad, "stop").is_err());
        let repair_format = json!({"type": "json_object", "repair_latex_escapes": true});
        let (_, repairing) =
            prepare_structured_format(Some(&repair_format), &messages, false).unwrap();
        let value = parse_structured_output(&repairing.unwrap(), bad, "stop").unwrap();
        assert_eq!(value["answer"], json!("the angle \\alpha and \\gamma_0"));

        // Root schemas that allow non-objects are rejected at preparation.
        let array_schema = json!({
            "type": "json_schema",
            "json_schema": {"name": "bad", "schema": {"type": "array", "items": {"type": "object"}}}
        });
        let error = prepare_structured_format(Some(&array_schema), &messages, false).unwrap_err();
        assert!(error.message().contains("only JSON objects"));
        let bad_refs = json!({
            "type": "json_schema",
            "json_schema": {"name": "bad", "schema": {"type": "object", "$ref": "https://other.example/schema"}}
        });
        let error = prepare_structured_format(Some(&bad_refs), &messages, false).unwrap_err();
        assert!(error.message().contains("only local schema references"));
    }

    #[test]
    fn schema_subset_validates_tool_arguments() {
        let schema = json!({
            "type": "object",
            "properties": {
                "count": {"type": "integer", "minimum": 1},
                "names": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
                "choice": {"enum": ["a", "b"]},
                "flag": {"type": ["boolean", "null"]},
                "nested": {"$ref": "#/$defs/nested"}
            },
            "required": ["count"],
            "additionalProperties": false,
            "$defs": {"nested": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}}
        });
        assert!(validate_json_schema(
            &json!({"count": 1, "names": ["a"], "choice": "a", "flag": null, "nested": {"x": "y"}}),
            &schema
        )
        .is_ok());
        assert!(validate_json_schema(&json!({"count": 0}), &schema).is_err());
        assert!(validate_json_schema(&json!({"count": 1, "names": []}), &schema).is_err());
        assert!(
            validate_json_schema(&json!({"count": 1, "names": ["a", "b", "c"]}), &schema).is_err()
        );
        assert!(validate_json_schema(&json!({"count": 1, "choice": "c"}), &schema).is_err());
        assert!(validate_json_schema(&json!({"names": ["a"]}), &schema).is_err());
        assert!(validate_json_schema(&json!({"count": 1, "extra": true}), &schema).is_err());
        assert!(validate_json_schema(&json!({"count": 1, "nested": {}}), &schema).is_err());
        assert!(validate_json_schema(&json!({"count": 1, "nested": {"x": "y"}}), &schema).is_ok());
        let cycle = json!({"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}});
        assert!(validate_json_schema(&json!({}), &cycle)
            .unwrap_err()
            .contains("cycle"));

        let definition = tool("read_file", json!({"path": {"type": "string"}}));
        let mut malformed = definition.clone();
        malformed.parameters["required"] = json!(["path"]);
        assert!(validate_arguments(&malformed, &args(&[("path", json!("a"))])).is_ok());
        assert!(validate_arguments(&malformed, &args(&[])).is_err());
        assert_eq!(
            definition.declared_type("path"),
            Some(vec!["string".to_string()])
        );
        assert_eq!(
            declared_type(
                &json!({"anyOf": [{"oneOf": [{"type": "integer"}, {"type": "boolean"}]}, {"type": "null"}]})
            ),
            Some(vec![
                "integer".to_string(),
                "boolean".to_string(),
                "null".to_string()
            ])
        );
        assert_eq!(
            declared_type(&json!({"anyOf": [{"$ref": "#/$defs/Flag"}, {"type": "null"}]})),
            None
        );
    }

    #[test]
    fn schema_extended_keywords_validate_tool_arguments() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "pattern": "^[a-z]+$"},
                "score": {
                    "type": "number",
                    "exclusiveMinimum": 0,
                    "exclusiveMaximum": 1,
                    "multipleOf": 0.25
                },
                "tags": {"type": "array", "uniqueItems": true}
            },
            "minProperties": 2,
            "maxProperties": 3
        });
        assert!(validate_json_schema(&json!({"name": "abc", "score": 0.5}), &schema).is_ok());
        assert!(validate_json_schema(&json!({"name": "ABC", "score": 0.5}), &schema).is_err());
        assert!(validate_json_schema(&json!({"name": "abc", "score": 0.3}), &schema).is_err());
        assert!(validate_json_schema(&json!({"name": "abc", "score": 1.0}), &schema).is_err());
        assert!(validate_json_schema(&json!({"name": "abc", "score": 0.0}), &schema).is_err());
        assert!(validate_json_schema(&json!({"name": "abc"}), &schema).is_err());
        assert!(
            validate_json_schema(&json!({"name": "abc", "tags": ["a", "a"]}), &schema).is_err()
        );
        assert!(validate_json_schema(
            &json!({"name": "abc", "score": 0.5, "tags": ["a"]}),
            &schema
        )
        .is_ok());
        assert!(validate_json_schema(
            &json!({"name": "abc", "score": 0.5, "tags": ["a"], "extra": true}),
            &schema
        )
        .is_err());
    }

    #[test]
    fn streaming_parser_translates_hy4_and_inkling_chunks() {
        let tool = tool(
            "get_weather",
            json!({"city": {"type": "string"}, "days": {"type": "integer"}}),
        );
        let hy4 = "Let me check.<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let mut parser = StreamingToolParser::new(vec![tool.clone()], true, true);
        let mut events = Vec::new();
        let mut bytes = 0;
        while bytes < hy4.len() {
            let mut end = (bytes + 7).min(hy4.len());
            while !hy4.is_char_boundary(end) {
                end -= 1;
            }
            events.extend(parser.feed(&hy4[bytes..end]));
            bytes = end;
        }
        events.extend(parser.finish());
        assert!(events.iter().any(|event| matches!(event, StreamingToolEvent::ToolStart { name, .. } if name == "get_weather")));
        let content: String = events
            .iter()
            .filter_map(|event| match event {
                StreamingToolEvent::Content(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(content.contains("Let me check."), "{content:?}");
        assert_eq!(parser.completed_calls(), 1);

        let inkling = "<|message_model|><|content_text|>Checking.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|content_model_end_sampling|>";
        let mut parser = StreamingToolParser::new(vec![tool.clone()], true, true);
        let mut events = Vec::new();
        let mut bytes = 0;
        while bytes < inkling.len() {
            let mut end = (bytes + 9).min(inkling.len());
            while !inkling.is_char_boundary(end) {
                end -= 1;
            }
            events.extend(parser.feed(&inkling[bytes..end]));
            bytes = end;
        }
        events.extend(parser.finish());
        assert!(events.iter().any(|event| matches!(event, StreamingToolEvent::ToolStart { name, .. } if name == "get_weather")));
        assert_eq!(parser.completed_calls(), 1);

        let ling = "Checking.<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n</tool_call>";
        let mut parser = StreamingToolParser::new(vec![tool.clone()], true, true);
        let mut events = Vec::new();
        let mut bytes = 0;
        while bytes < ling.len() {
            let mut end = (bytes + 5).min(ling.len());
            while !ling.is_char_boundary(end) {
                end -= 1;
            }
            events.extend(parser.feed(&ling[bytes..end]));
            bytes = end;
        }
        events.extend(parser.finish());
        assert!(events.iter().any(|event| matches!(event, StreamingToolEvent::ToolStart { name, .. } if name == "get_weather")));
        assert_eq!(parser.completed_calls(), 1);
    }

    #[test]
    fn streaming_parser_splits_think_reasoning_events() {
        let tool = tool("get_weather", json!({"city": {"type": "string"}}));
        let mut parser = StreamingToolParser::new(vec![tool], true, true);
        let mut events = Vec::new();
        for chunk in ["<thi", "nk>pla", "n</think>ans", "wer"] {
            events.extend(parser.feed(chunk));
        }
        events.extend(parser.finish());
        let reasoning: String = events
            .iter()
            .filter_map(|event| match event {
                StreamingToolEvent::Reasoning(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let content: String = events
            .iter()
            .filter_map(|event| match event {
                StreamingToolEvent::Content(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "answer");
    }

    #[test]
    fn template_family_selects_output_dialect() {
        let tool = tool("get_weather", json!({"city": {"type": "string"}}));
        let hy4 = "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let out = parse_output_for_template(
            hy4,
            "<tool_calls{}>",
            &[tool.clone()],
            true,
            true,
            Some("stop"),
        );
        assert_eq!(out.calls.len(), 1);
        let ling = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n</tool_call>";
        let out = parse_output_for_template(
            ling,
            "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key>",
            &[tool.clone()],
            true,
            true,
            Some("stop"),
        );
        assert_eq!(out.calls.len(), 1);
        let inh = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|content_model_end_sampling|>";
        let out = parse_output_for_template(
            inh,
            "<|content_invoke_tool_json|>",
            &[tool.clone()],
            true,
            true,
            Some("stop"),
        );
        assert_eq!(out.calls.len(), 1);
        let json_call =
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>";
        let out = parse_output_for_template(
            json_call,
            "<tool_call> tools \"name\"",
            &[tool],
            false,
            true,
            Some("stop"),
        );
        assert_eq!(out.calls.len(), 1);
    }

    #[test]
    fn auto_dialect_detection_and_finalize() {
        let tool = tool(
            "get_weather",
            json!({"city": {"type": "string"}, "days": {"type": "integer"}}),
        );
        let hy4 = "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        assert_eq!(detect_output_dialect(hy4), OutputDialect::Hy4);
        let ling = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n</tool_call>";
        assert_eq!(detect_output_dialect(ling), OutputDialect::Ling32);
        let ink = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|content_model_end_sampling|>";
        assert_eq!(detect_output_dialect(ink), OutputDialect::Inkling);
        assert_eq!(detect_output_dialect("plain"), OutputDialect::Default);
        let hy4_out = finalize_output_auto(hy4, &[tool.clone()], true, true, "stop");
        assert_eq!(hy4_out.calls.len(), 1);
        let ling_out = finalize_output_auto(ling, &[tool.clone()], true, true, "stop");
        assert_eq!(ling_out.calls.len(), 1);
        let ink_out = finalize_output_auto(ink, &[tool], true, true, "stop");
        assert_eq!(ink_out.calls.len(), 1);
    }

    #[test]
    fn parse_output_inkling_translates_and_parses_calls() {
        let tool = tool(
            "get_weather",
            json!({"city": {"type": "string"}, "days": {"type": "integer"}}),
        );
        let raw = "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>Checking.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\",\"days\":3}}<|content_model_end_sampling|>";
        let output = parse_output_inkling(raw, &[tool], true, true, Some("stop"));
        assert_eq!(output.calls.len(), 1);
        assert_eq!(output.calls[0].name, "get_weather");
        assert_eq!(output.calls[0].arguments.get("city"), Some(&json!("Tokyo")));
        assert_eq!(output.calls[0].arguments.get("days"), Some(&json!(3)));
        assert_eq!(output.unread, 0);
        assert!(output.content.contains("<think>plan</think>"));
        assert!(output.content.contains("Checking."));
    }

    #[test]
    fn finalize_output_dialects_keep_calls_and_markers() {
        let tool = tool(
            "get_weather",
            json!({"city": {"type": "string"}, "days": {"type": "integer"}}),
        );
        let hy4 = "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let out = finalize_output_hy4(hy4, &[tool.clone()], true, true, "stop");
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].name, "get_weather");
        assert_eq!(out.content, "");
        let ling = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n</tool_call>";
        let out = finalize_output_ling32(ling, &[tool], true, true, "stop");
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].name, "get_weather");
        assert_eq!(out.content, "");
    }

    #[test]
    fn parse_output_ling32_translates_and_parses_calls() {
        let tool = tool(
            "get_weather",
            json!({"city": {"type": "string"}, "days": {"type": "integer"}}),
        );
        let raw = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>";
        let output = parse_output_ling32(raw, &[tool], true, true, Some("stop"));
        assert_eq!(output.calls.len(), 1);
        assert_eq!(output.calls[0].name, "get_weather");
        assert_eq!(output.calls[0].arguments.get("city"), Some(&json!("Paris")));
        assert_eq!(output.calls[0].arguments.get("days"), Some(&json!(3)));
        assert_eq!(output.unread, 0);
        assert_eq!(output.content, "");
    }

    #[test]
    fn schema_tuple_format_and_dependencies() {
        let schema = json!({
            "type": "object",
            "properties": {
                "date": {"type": "string", "format": "date"},
                "pair": {
                    "type": "array",
                    "items": [{"type": "string"}, {"type": "integer"}],
                    "additionalItems": false
                },
                "a": {"type": "string"},
                "b": {"type": "string"}
            },
            "dependentRequired": {"a": ["b"]}
        });
        assert!(
            validate_json_schema(&json!({"date": "2026-12-27", "pair": ["x", 2]}), &schema).is_ok()
        );
        assert!(validate_json_schema(&json!({"date": "not-a-date"}), &schema).is_err());
        assert!(validate_json_schema(&json!({"pair": [1, "x"]}), &schema).is_err());
        assert!(validate_json_schema(&json!({"pair": ["x", 2, "extra"]}), &schema).is_err());
        assert!(validate_json_schema(&json!({"a": "x"}), &schema).is_err());
        assert!(validate_json_schema(&json!({"a": "x", "b": "y"}), &schema).is_ok());
    }

    #[test]
    fn schema_dependent_schemas_validate() {
        let schema = json!({
            "type": "object",
            "properties": {"credit_card": {"type": "string"}},
            "dependentSchemas": {
                "credit_card": {"required": ["billing_address"]}
            }
        });
        assert!(validate_json_schema(&json!({}), &schema).is_ok());
        assert!(validate_json_schema(&json!({"credit_card": "x"}), &schema).is_err());
        assert!(validate_json_schema(
            &json!({"credit_card": "x", "billing_address": "y"}),
            &schema
        )
        .is_ok());
    }

    #[test]
    fn parse_output_hy4_translates_and_parses_calls() {
        let tool = tool(
            "get_weather",
            json!({"city": {"type": "string"}, "days": {"type": "integer"}}),
        );
        let raw = "<think:opensource>plan</think:opensource>Let me check.<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let output = parse_output_hy4(raw, &[tool], true, true, Some("stop"));
        assert_eq!(output.calls.len(), 1);
        assert_eq!(output.calls[0].name, "get_weather");
        assert_eq!(output.calls[0].arguments.get("city"), Some(&json!("Tokyo")));
        assert_eq!(output.calls[0].arguments.get("days"), Some(&json!(3)));
        assert_eq!(output.unread, 0);
        assert!(output.content.contains("<think>plan</think>"));
        assert!(output.content.ends_with("Let me check."));
    }

    #[test]
    fn parse_output_recovers_drifted_function_openers() {
        let tool = tool("functions.exec", json!({"input": {"type": "string"}}));
        for opener in [
            "<=functions.exec>",
            "<function:functions.exec>",
            "<function =functions.exec>",
            "<functions.exec>",
            "<= functions.exec >",
        ] {
            let raw = format!(
                "<tool_call>\n{opener}\n<parameter=input>\n1+1\n</parameter>\n</function>\n</tool_call>"
            );
            let output = parse_output(&raw, &[tool.clone()], true, true, Some("stop"));
            assert_eq!(output.calls.len(), 1, "opener {opener}");
            assert_eq!(output.calls[0].name, "functions.exec");
            assert_eq!(output.calls[0].arguments.get("input"), Some(&json!("1+1")));
            assert_eq!(output.content, "", "opener {opener}");
            assert_eq!(output.unread, 0, "opener {opener}");
        }

        let raw = "<tool_call>\n<=missing>\n<parameter=input>\n1\n</parameter>\n</function>\n</tool_call>";
        let output = parse_output(raw, &[tool], true, true, Some("stop"));
        assert!(output.calls.is_empty());
        assert_eq!(output.unread, 1);
        assert_eq!(output.content, raw);

        for raw in [
            "Use a <tool_call> block for that.",
            "<tool_call> then the name",
        ] {
            let output = parse_output(raw, &[], true, true, Some("stop"));
            assert!(output.calls.is_empty());
            assert_eq!(output.content, raw);
        }
    }

    #[test]
    fn tool_definition_conversions_and_validation() {
        let openai = json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                "strict": true
            }
        });
        let definition = ToolDefinition::from_openai(&openai).unwrap();
        assert_eq!(definition.name, "read_file");
        assert_eq!(definition.description, "Read a file.");
        assert_eq!(definition.strict, Some(true));
        assert_eq!(
            definition.parameter_names(),
            ["path".to_string()].into_iter().collect()
        );
        assert_eq!(definition.to_openai_value(), openai);
        assert_eq!(definition.to_template_value()["name"], "read_file");
        assert_eq!(
            definition.to_anthropic_value()["input_schema"],
            definition.parameters
        );

        let responses =
            json!({"type": "function", "name": "t", "parameters": {"properties": {"b": {}}}});
        assert_eq!(ToolDefinition::from_openai(&responses).unwrap().name, "t");
        let anthropic =
            json!({"name": "t", "description": "d", "input_schema": {"properties": {"a": {}}}});
        let definition = ToolDefinition::from_anthropic(&anthropic).unwrap();
        assert_eq!(definition.to_anthropic_value(), anthropic);
        let template = json!({"name": "t", "description": "d", "parameters": {"type": "object"}});
        assert_eq!(
            ToolDefinition::from_template(&template)
                .unwrap()
                .to_template_value(),
            template
        );
        let mcp = json!({"name": "remote", "description": "d", "inputSchema": {"type": "object"}});
        let definition = ToolDefinition::from_mcp("server__remote", &mcp).unwrap();
        assert_eq!(definition.name, "server__remote");
        assert_eq!(definition.parameters, json!({"type": "object"}));

        assert!(ToolDefinition::new("", "", json!({"type": "object"})).is_err());
        assert!(ToolDefinition::new("t", "", json!("not a schema")).is_err());
        assert!(ToolDefinition::from_openai(
            &json!({"type": "function", "function": {"name": ""}})
        )
        .is_err());
        assert!(ToolDefinition::from_template(&json!({"description": "no name"})).is_err());
        let bare =
            ToolDefinition::from_openai(&json!({"name": "bare", "description": "d"})).unwrap();
        assert_eq!(bare.parameters, json!({"type": "object", "properties": {}}));
    }

    #[test]
    fn mcp_result_text_and_caps() {
        let result = json!({
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "resource", "resource": {"uri": "file:///x", "mimeType": "text/plain"}},
                {"type": "resource_link", "name": "doc", "uri": "u"},
                {"type": "image", "mimeType": "image/png", "data": "AAAA"},
                {"type": "custom", "a": 1}
            ]
        });
        // serde_json's map sorts keys, so the generic block's JSON has `a` before `type`.
        assert_eq!(
            result_text(&result),
            "hi\n[resource file:///x (text/plain), not shown]\n[resource link: doc u]\n[image (image/png, 3 bytes): not shown to the model]\n{\"a\": 1, \"type\": \"custom\"}"
        );
        let structured_only = json!({"structuredContent": {"answer": 4}});
        assert_eq!(result_text(&structured_only), "{\"answer\": 4}");
        let resource_text =
            json!({"content": [{"type": "resource", "resource": {"text": "body"}}]});
        assert_eq!(result_text(&resource_text), "body");

        let (capped, truncated) = cap_text("abcdefghij", 4);
        assert!(truncated);
        assert_eq!(
            capped,
            "abcd\n\n[... truncated: the tool returned 10 characters; only the first 4 are shown]"
        );
        let (unchanged, truncated) = cap_text("short", 10);
        assert!(!truncated);
        assert_eq!(unchanged, "short");

        let result = json!({"content": [{"type": "text", "text": "bad"}], "isError": true});
        let tool_result = ToolResult::from_mcp_result(Some("call_1".to_string()), "t", &result, 0);
        assert!(tool_result.is_error);
        assert_eq!(tool_result.content, "error: bad");
        assert_eq!(tool_result.call_id.as_deref(), Some("call_1"));
        let result = json!({"isError": true, "content": []});
        let tool_result = ToolResult::from_mcp_result(None, "t", &result, 0);
        assert_eq!(tool_result.content, "error: the tool reported an error");
        let message = ToolResult::text(None, "t", "ok").to_tool_message();
        assert_eq!(message["role"], "tool");
        assert_eq!(message["content"], "ok");
    }

    #[test]
    fn registry_routes_namespaced_tools_and_error_envelopes() {
        let definition = ToolDefinition::new(
            "read_file",
            "Read a file.",
            json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": false
            }),
        )
        .unwrap();
        let handler_definition =
            ToolDefinition::new("explode", "", json!({"type": "object", "properties": {}}))
                .unwrap();
        let seen: Arc<Mutex<Vec<(String, String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_by_handler = Arc::clone(&seen);
        let handler: ToolHandler = Box::new(move |server, tool, arguments| {
            seen_by_handler.lock().unwrap().push((
                server.to_string(),
                tool.to_string(),
                Value::Object(arguments.clone()),
            ));
            match tool {
                "read_file" => Ok(json!({
                    "content": [{"type": "text", "text": format!("read {}", arguments["path"].as_str().unwrap_or(""))}]
                })),
                "explode" => Err("boom".to_string()),
                _ => Ok(json!("plain")),
            }
        });
        let mut registry = ToolRegistry::new().with_handler(handler);
        let model_name = registry
            .register_server_tool("files", definition.clone())
            .unwrap();
        assert_eq!(model_name, "files__read_file");
        assert_eq!(registry.register(handler_definition).unwrap(), "explode");
        let mut colliding = definition.clone();
        colliding.name = "files__read_file".to_string();
        assert!(registry.register(colliding).is_err(), "duplicate name");
        let route = registry.route("files__read_file").unwrap();
        assert_eq!(route.server.as_deref(), Some("files"));
        assert_eq!(route.remote_name, "read_file");
        assert_eq!(route.definition.name, "files__read_file");
        assert_eq!(
            registry.openai_tools()[0]["function"]["name"],
            "files__read_file"
        );
        assert_eq!(registry.anthropic_tools()[0]["name"], "files__read_file");
        assert_eq!(registry.template_tools()[0]["name"], "files__read_file");

        let call =
            ToolCall::new("files__read_file", args(&[("path", json!("a.txt"))])).with_id("call_1");
        let result = registry.call(&call);
        assert!(!result.is_error);
        assert_eq!(result.content, "read a.txt");
        assert_eq!(result.call_id.as_deref(), Some("call_1"));
        assert_eq!(result.name, "files__read_file");
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[(
                "files".to_string(),
                "read_file".to_string(),
                json!({"path": "a.txt"})
            )]
        );

        // Invalid arguments never reach the handler.
        let before = seen.lock().unwrap().len();
        let invalid = registry.call(&ToolCall::new("files__read_file", args(&[])));
        assert!(invalid.is_error);
        assert!(invalid.content.starts_with("error: invalid arguments"));
        assert_eq!(seen.lock().unwrap().len(), before);
        let extra = registry.call(&ToolCall::new(
            "files__read_file",
            args(&[("path", json!("a")), ("extra", json!(1))]),
        ));
        assert!(extra.is_error);
        assert!(extra.content.contains("additional property"));

        let unknown = registry.call(&ToolCall::new("nope", Map::new()));
        assert!(unknown.is_error);
        assert_eq!(unknown.content, "error: there is no tool named 'nope'");
        let exploded = ToolCall::new("explode", Map::new()).with_id("call_2");
        let result = registry.call(&exploded);
        assert!(result.is_error);
        assert_eq!(result.content, "error: boom");
        assert_eq!(result.call_id.as_deref(), Some("call_2"));

        // Calls route in order (parallel calls answered deterministically).
        let results = registry.call_all(&[
            ToolCall::new("files__read_file", args(&[("path", json!("a"))])),
            ToolCall::new("files__read_file", args(&[("path", json!("b"))])),
        ]);
        assert_eq!(results[0].content, "read a");
        assert_eq!(results[1].content, "read b");

        // A handler returning a plain value becomes text; structuredContent is kept.
        let string_tool = ToolDefinition::new("echo", "", json!({"type": "object"})).unwrap();
        let mut registry2 = ToolRegistry::new().with_handler(Box::new(|_, tool, _| {
            if tool == "echo" {
                Ok(json!("plain"))
            } else {
                Ok(json!({
                    "content": [{"type": "text", "text": "0123456789"}],
                    "structuredContent": {"answer": 4}
                }))
            }
        }));
        registry2.register(string_tool).unwrap();
        registry2
            .register(ToolDefinition::new("long", "", json!({"type": "object"})).unwrap())
            .unwrap();
        let echoed = registry2.call(&ToolCall::new("echo", Map::new()));
        assert_eq!(echoed.content, "plain");
        assert_eq!(echoed.structured_content, None);
        let mut capped = ToolRegistry::new().with_max_result_chars(4).with_handler(Box::new(|_, _, _| {
            Ok(json!({"content": [{"type": "text", "text": "abcdefghij"}], "structuredContent": {"answer": 4}}))
        }));
        capped
            .register(ToolDefinition::new("long", "", json!({"type": "object"})).unwrap())
            .unwrap();
        let long = capped.call(&ToolCall::new("long", Map::new()));
        assert!(long.truncated);
        assert_eq!(long.full_chars, 10);
        assert!(long.content.starts_with(
            "abcd\n\n[... truncated: the tool returned 10 characters; only the first 4 are shown]"
        ));
        assert_eq!(long.structured_content, Some(json!({"answer": 4})));

        // Missing handler is an error result, not a panic.
        let mut empty = ToolRegistry::new();
        empty
            .register(ToolDefinition::new("t", "", json!({"type": "object"})).unwrap())
            .unwrap();
        let result = empty.call(&ToolCall::new("t", Map::new()));
        assert!(result.is_error);
        assert!(result.content.contains("no handler is registered"));

        // MCP names are cleaned, capped at 64 chars and collide with _2.
        let mut names = ToolRegistry::new();
        let first = names
            .register_server_tool("a.b", tool("t", json!({})))
            .unwrap();
        let second = names
            .register_server_tool("a b", tool("t", json!({})))
            .unwrap();
        assert_eq!(first, "a_b__t");
        assert_eq!(second, "a_b__t_2");
        let long_tool = names
            .register_server_tool(
                "server with a very very very very very long name",
                tool("and a very very very very very long tool name", json!({})),
            )
            .unwrap();
        assert!(long_tool.chars().count() <= 64);
    }

    #[test]
    fn server_markers_match_reference_fixtures() {
        let declared: Vec<String> = ["read", "write", "search"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let declared_long: Vec<String> = ["read_file", "write"]
            .into_iter()
            .map(str::to_string)
            .collect();
        assert_eq!(
            closest_declared("read_file", &declared).as_deref(),
            Some("read")
        );
        assert_eq!(
            closest_declared("ReadFile", &declared_long).as_deref(),
            Some("read_file")
        );
        assert_eq!(
            closest_declared("serch", &declared).as_deref(),
            Some("search")
        );
        assert_eq!(closest_declared("execute_gdscript", &declared), None);
        assert_eq!(
            closest_declared("file", &["read_file".to_string(), "write_file".to_string()]),
            None
        );
        assert_eq!(
            closest_declared(
                "gashfunction_calls",
                &["grep".to_string(), "read".to_string()]
            ),
            None
        );
        assert_eq!(closest_declared("x", &[]), None);
        assert_eq!(
            rejected_tool_call_entry("read_file", &declared),
            json!({"name": "read_file", "reason": "undeclared", "closest_declared": "read"})
        );
        assert_eq!(
            rejected_tool_call_entry("execute_gdscript", &declared),
            json!({"name": "execute_gdscript", "reason": "undeclared"})
        );
        assert_eq!(
            unread_tool_markup_entry("cut_off", 0),
            json!({"reason": "cut_off", "chars": 0})
        );

        // dead_markup_tail: a closed block -> unreadable; an unclosed block -> cut_off.
        let closed = "I will check.\n<tool_call>\n<function=get_indicators>\n<parameter=symbol>\n600076\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            dead_markup_tail(closed),
            Some(("I will check.\n".len(), "unreadable"))
        );
        let cut = "I will check.\n<tool_call>\n<function=write>\n<parameter=content>\nxxxx";
        assert_eq!(
            dead_markup_tail(cut),
            Some((("I will check.\n").len(), "cut_off"))
        );
        assert_eq!(dead_markup_tail("plain answer"), None);
        let names = markup_names(closed);
        assert_eq!(names, vec!["get_indicators".to_string()]);
        let json_names =
            markup_names("<tool_call>\n{\"name\": \"write\", \"arguments\": {}}\n</tool_call>");
        assert_eq!(json_names, vec!["write".to_string()]);
        assert!(markup_names("no markup").is_empty());
    }

    #[test]
    fn streaming_parser_emits_incremental_tool_events_without_tag_leakage() {
        let tools = vec![ToolDefinition::new(
            "lookup",
            "Look a value up",
            json!({
                "type": "object",
                "properties": {
                    "q": {"type": "string"},
                    "n": {"type": "integer"}
                }
            }),
        )
        .unwrap()];
        let mut parser = StreamingToolParser::new(tools.clone(), true, true);
        let events = parser.feed("Before ");
        assert_eq!(
            events,
            vec![StreamingToolEvent::Content("Before ".to_string())]
        );
        let events = parser.feed("<tool_call>\n<function=lookup>\n<parameter=q>\n");
        assert_eq!(
            events,
            vec![StreamingToolEvent::ToolStart {
                index: 0,
                name: "lookup".to_string()
            }]
        );
        assert!(parser.feed("x\n").is_empty());
        let events = parser.feed("</parameter>\n<parameter=n>\n7");
        assert_eq!(
            events,
            vec![StreamingToolEvent::ToolArgumentsDelta {
                index: 0,
                delta: "{\"q\":\"x\"".to_string()
            }]
        );
        let events = parser.feed("\n</parameter>\n</function>\n</tool_call>After");
        assert_eq!(
            events,
            vec![
                StreamingToolEvent::ToolArgumentsDelta {
                    index: 0,
                    delta: ",\"n\":7".to_string()
                },
                StreamingToolEvent::ToolArgumentsDelta {
                    index: 0,
                    delta: "}".to_string()
                },
                StreamingToolEvent::Content("After".to_string()),
            ]
        );
        assert_eq!(parser.started_calls(), 1);
        assert_eq!(parser.completed_calls(), 1);
        assert!(parser.finish().is_empty());

        // Undeclared tools are suppressed with no content tag leakage.
        let mut parser = StreamingToolParser::new(Vec::new(), true, true);
        let events = parser.feed(
            "<tool_call>\n<function=missing>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>tail",
        );
        assert_eq!(
            events,
            vec![StreamingToolEvent::Content("tail".to_string())]
        );
        assert_eq!(parser.started_calls(), 0);

        // JSON tool-call bodies stream their start + serialized arguments as
        // soon as the object closes, before `</tool_call>`/Done arrives.
        let mut parser = StreamingToolParser::new(tools, true, true);
        let events = parser.feed("<tool_call>{\"name\":\"lookup\",\"arguments\":");
        assert!(events.is_empty(), "incomplete JSON must wait: {events:?}");
        let events = parser.feed("{\"q\":\"x\"}}</tool_call>");
        assert_eq!(
            events,
            vec![
                StreamingToolEvent::ToolStart {
                    index: 0,
                    name: "lookup".to_string()
                },
                StreamingToolEvent::ToolArgumentsDelta {
                    index: 0,
                    delta: "{\"q\":\"x\"}".to_string()
                }
            ]
        );
        assert_eq!(parser.started_calls(), 1);
        assert_eq!(parser.completed_calls(), 1);
    }

    #[test]
    fn schema_property_names_validate() {
        let schema = json!({
            "type": "object",
            "propertyNames": {"type": "string", "pattern": "^[a-z_]+$"}
        });
        assert!(validate_json_schema(&json!({"good_key": 1}), &schema).is_ok());
        assert!(validate_json_schema(&json!({"Bad": 1}), &schema).is_err());
    }

    #[test]
    fn model_content_adds_cached_image_paths() {
        let mut result =
            ToolResult::text(Some("id".into()), "img", "[image: not shown to the model]");
        result.images.push(
            json!({"url":"tool-media/abc.png","mimeType":"image/png","name":"tool-image.png"}),
        );
        let content = result
            .model_content_in(std::path::Path::new("/media"))
            .unwrap();
        assert!(content[0]["text"]
            .as_str()
            .unwrap()
            .contains("image attached]"));
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["source"], "/media/abc.png");
    }
}
