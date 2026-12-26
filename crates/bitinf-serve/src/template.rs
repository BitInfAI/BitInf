//! Chat-template rendering and request normalization.
//!
//! Two renderers are provided:
//!
//! * [`ChatTemplate`] executes real Jinja with `minijinja` using the same
//!   environment settings as reference's Python `ChatTemplate` (`trim_blocks`,
//!   `lstrip_blocks`, the `tojson` filter, `raise_exception`, and the builtin
//!   `namespace()` / `loop.previtem` / `loop.nextitem` support).
//!   [`ChatTemplate::reference_default`] compiles the embedded default
//!   `terminal/serve/chat_template.jinja`; [`ChatTemplate::reference_family`]
//!   compiles the embedded Qwen4, Hy4, Ling-3.2 and Inkling-2 templates;
//!   [`ChatTemplate::from_path`] loads a model pack's own template.
//!   [`ChatTemplate::dialect`] and [`tool_format`] expose the model-family
//!   tool-call/reasoning dialect. Qwen4/Hy4/Ling-3.2/Inkling-2 kwargs
//!   normalization and Inkling tool-argument canonicalization are applied by
//!   the renderer. Family defaults honor `reference_INKLING_EFFORT`,
//!   `reference_KEEP_EMPTY_TURNS=1`, and (local-serve extension)
//!   `reference_LING32_THINKING`; `render_for_generation` applies Inkling's
//!   `finish_prompt` opener when thinking is off.
//! * [`ChatTemplateFallback`] is the deterministic, engine-free ChatML
//!   renderer retained for offline callers and existing tests. It reproduces
//!   the default template's behavior for the supported option set.
//!
//! [`LocalServeAssets`] loads a tokenizer pack directory (tokenizer files +
//! optional `chat_template.jinja`, falling back to the embedded default) and
//! provides `render_and_encode`: literal-tag marking, template rendering and
//! plain-span tokenization together, mirroring reference serve's `encode_prompt`.
//!
//! The module also ports the pure message/tool/kwargs normalization from
//! `terminal/serve/frontend.py` (`openai_to_messages`, `_late_system_to_user`,
//! `_check_parts`, `_parts_of`, `_tool_list`, `tool_arguments`), the
//! dialect-aware media extension (default/Hy4/Ling32 keep video; Qwen4 also
//! keeps audio; Inkling keeps images only), the literal-tag marking helpers used before rendering (`mark_think_literals`,
//! `unmark_think_literals`, `literal_tags`), and the structured-output
//! request/validation path from `terminal/serve/structured.py`
//! ([`prepare_format`], [`StructuredFormat`], [`extract_json`],
//! [`repair_latex_escapes`]).
//!
//! # Dialect and compatibility gaps
//!
//! * The default and embedded Qwen4/Hy4/Ling-3.2/Inkling-2 templates render
//!   through the same minijinja path. Other vendor templates can still need
//!   Python helper methods or filters not in this shim. The Inkling
//!   `finish_prompt` generation opener is applied automatically by
//!   `render_for_generation`; the forced-thinking marker rewrite and the global
//!   Ling-3.2 thinking default remain caller/config concerns.
//! * reference registers a no-op `{% generation %}` extension; this port strips
//!   those tags (including whitespace control) before compiling. Other Jinja
//!   extensions still need minijinja builtins.
//! * Python methods are shimmed for the shipped templates and common HF
//!   templates: `str.startswith`/`endswith` (string or sequence),
//!   `strip`/`lstrip`/`rstrip`, `split`/`rsplit`/`splitlines`,
//!   `partition`/`rpartition`, `find`/`rfind`/`index`/`rindex`, `count`,
//!   `format`, `replace`, `lower`/`upper`/`title`/`capitalize`/`swapcase`,
//!   `join`, `removeprefix`/`removesuffix`, and `dict.get`/`items`/`keys`/
//!   `values`. Other Python-only methods need additions.
//! * `tojson` insertion order is impossible to preserve with the current
//!   dependency features: `serde_json::Map` and minijinja's `ValueMap` are
//!   BTreeMap-backed without `preserve_order`, so object keys are always
//!   lexicographic for both input values and template literals. This is
//!   deterministic and documented; `sort_keys=false` cannot restore Python
//!   insertion order. `tojson` supports `ensure_ascii`, `sort_keys`,
//!   `separators`, and `indent`.
//! * The structured-output schema validator is a subset: object roots,
//!   `$ref` only local, `type`/`enum`/`const`, `required`/`properties`/
//!   `additionalProperties`, array `items` (including tuple `items` +
//!   `additionalItems`), `minItems`/`maxItems`/`uniqueItems`, string/number
//!   bounds including `exclusiveMinimum`/`exclusiveMaximum`/`multipleOf`,
//!   `minProperties`/`maxProperties`, `pattern` through the shared regex
//!   engine (look-around/backreferences are errors), common `format` values
//!   (date, time, date-time, email, uri, uri-reference, uuid, ipv4, ipv6,
//!   hostname; unknown formats are ignored annotations), `dependentRequired`/
//!   `dependentSchemas`/legacy `dependencies`, `not`, `if`/`then`/`else`, and
//!   `anyOf`/`oneOf`/`allOf`. `patternProperties`, `contains`,
//!   `propertyNames` is supported; remote refs, duplicate JSON keys, and
//!   non-finite constants remain unhandled; `extract_json` approximates Python's
//!   `JSONDecoder.raw_decode` array probe.
//! * `tool_format` detection follows reference's marker checks without its
//!   `<function=[^>]*>` regex scan; unusual template spellings may classify as
//!   `Other`.
//! * `env_to_user` is implemented (`BITINF_ENV_TO_USER=1` opt-in) and moves an
//!   opencode `<env>` block to the first user turn. `BITINF_KEEP_EMPTY_TURNS`
//!   or `reference_KEEP_EMPTY_TURNS` seeds [`RenderOptions::keep_empty_turns`]
//!   at default-options construction; callers can still override explicitly.
//! * `tool_arguments` recovers complete members from a truncated JSON object via
//!   `tools::cut_arguments`; unrecoverable strings become
//!   `{"arguments": <raw text>}`.
//! * The global stable-tool-order cache (`_stable_tool_order`) is module
//!   state and is not ported; tool order is the caller's order.
//! * `mark_think_literals` / `unmark_think_literals` use the literal tags and
//!   private-use marks below. `unmark_think_literals` reports character
//!   (Unicode scalar) offsets like Python string indices, not byte offsets.
//! * The generation-time capability probes (`ChatTemplate._detect_caps`) and
//!   the output parser are outside this slice.
//!
//! Rendering and normalization are synchronous. [`ChatTemplate::from_path`]
//! and [`LocalServeAssets::load`] read the filesystem; the fallback and the
//! embedded templates do not.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use bitinf_control::tokenizer::{regex_is_match, PromptEncoder, Tokenizer};
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, ErrorKind, Value as JinjaValue};
use serde_json::{json, Map, Value};

/// `<|im_start|>` turn opener used by the ChatML fallback.
pub const CHATML_START: &str = "<|im_start|>";
/// `<|im_end|>` turn closer used by the ChatML fallback.
pub const CHATML_END: &str = "<|im_end|>";
/// ChatML system turn label.
pub const SYSTEM_ROLE: &str = "system";
/// ChatML user turn label.
pub const USER_ROLE: &str = "user";
/// ChatML assistant turn label.
pub const ASSISTANT_ROLE: &str = "assistant";
/// ChatML tool turn label (rendered inside a user turn).
pub const TOOL_ROLE: &str = "tool";
/// Thinking start tag emitted around assistant reasoning.
pub const THINK_START: &str = "<think>";
/// Thinking end tag.
pub const THINK_END: &str = "</think>";
/// Tool-call wrapper opener.
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
/// Tool-call wrapper closer.
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
/// Tool-response opener for `tool` messages.
pub const TOOL_RESPONSE_OPEN: &str = "<tool_response>";
/// Tool-response closer for `tool` messages.
pub const TOOL_RESPONSE_CLOSE: &str = "</tool_response>";
/// Image placeholder written for image content parts.
pub const IMAGE_TOKEN: &str = "<|vision_start|><|image_pad|><|vision_end|>";
/// Video placeholder written for video content parts.
pub const VIDEO_TOKEN: &str = "<|vision_start|><|video_pad|><|vision_end|>";
/// Audio placeholder written for audio content parts by templates that
/// support them (Qwen4).
pub const AUDIO_TOKEN: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

/// Tool-call spelling documented by a chat template (port of reference
/// `serve/toolformat.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolFormat {
    None,
    Xml,
    Json,
    Dsml,
    Hy4,
    Ling32,
    Inkling2,
    Other,
}

impl ToolFormat {
    /// The reference name (`"xml"`, `"json"`, `"dsml"`, `"hy4"`, `"ling32"`,
    /// `"inkling2"`, `"none"`, `"other"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Xml => "xml",
            Self::Json => "json",
            Self::Dsml => "dsml",
            Self::Hy4 => "hy4",
            Self::Ling32 => "ling32",
            Self::Inkling2 => "inkling2",
            Self::Other => "other",
        }
    }
}

impl fmt::Display for ToolFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Which tool-call spelling `source` documents.
pub fn tool_format(source: &str) -> ToolFormat {
    if source.is_empty() {
        return ToolFormat::None;
    }
    if source.contains("｜DSML｜") {
        return ToolFormat::Dsml;
    }
    if source.contains("<tool_calls{}>") {
        return ToolFormat::Hy4;
    }
    if source.contains("<tool_call>{function-name}")
        && source.contains("<arg_key>{arg-key-1}</arg_key>")
        && !source.contains(":opensource")
    {
        return ToolFormat::Ling32;
    }
    if source.contains("<|content_invoke_tool_json|>")
        || source.contains("tool_declare<|content_xml|>")
    {
        return ToolFormat::Inkling2;
    }
    let has_call = source.contains("<tool_call>");
    let has_xml = source.contains("<function=") && source.contains("<parameter=");
    if has_call && has_xml {
        return ToolFormat::Xml;
    }
    if has_call
        && source.contains("tools")
        && (source.contains("\"name\"")
            || source.contains("'name'")
            || source.contains("| tojson")
            || source.contains("|tojson"))
    {
        return ToolFormat::Json;
    }
    if !source.contains("tools") && !has_call {
        return ToolFormat::None;
    }
    ToolFormat::Other
}

/// The chat-template dialect this template needs beyond plain Jinja.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateDialect {
    /// reference's default Qwen/ChatML template.
    Default,
    /// Qwen4-35B-A3B: effort words off/low/high/xhigh, `<|im_start|>tool` turns.
    Qwen4,
    /// Tencent Hy4-Flash: `:opensource` tagged tools/reasoning and no_think/high/max.
    Hy4,
    /// inclusionAI Ling-3.2-Air: tool_call NAME / arg_key / arg_value spelling.
    Ling32,
    /// Thinking Machines Inkling-2-Mini: channel tokens and effort numbers.
    Inkling2,
    /// Some other template.
    Other,
}

/// Detect the dialect for `source` using the same markers as reference's
/// `ChatTemplate.__init__`.
pub fn detect_template_dialect(source: &str) -> TemplateDialect {
    if source.contains("<|content_invoke_tool_json|>")
        || source.contains("tool_declare<|content_xml|>")
    {
        return TemplateDialect::Inkling2;
    }
    if source.contains("<tool_calls{}>") || source.contains("<｜reasoning_mode") {
        return TemplateDialect::Hy4;
    }
    if tool_format(source) == ToolFormat::Ling32 {
        return TemplateDialect::Ling32;
    }
    if source.contains("Reasoning effort is set to")
        && source.contains("<function={function-name}>")
    {
        return TemplateDialect::Qwen4;
    }
    if source.contains("You have access to the following functions:")
        && source.contains("<function=example_function_name>")
    {
        return TemplateDialect::Default;
    }
    TemplateDialect::Other
}

/// A template shipped/embedded by this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateFamily {
    Default,
    Qwen4,
    Hy4,
    Ling32,
    Inkling2,
}

const REASONING_XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const REASONING_LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

const TOOLS_PREFIX: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_SUFFIX: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// A tagged literal that must be encoded as ordinary text rather than as a
/// special token (reference's `THINK_TAGS`).
pub const THINK_TAGS: [(&str, &str); 2] = [("<think>", "\u{F0E01}"), ("</think>", "\u{F0E02}")];

/// Vision marker literals and their private-use marks (`VISION_TAGS`).
pub const VISION_TAGS: [(&str, &str); 4] = [
    ("<|vision_start|>", "\u{F0E03}"),
    ("<|image_pad|>", "\u{F0E04}"),
    ("<|vision_end|>", "\u{F0E05}"),
    ("<|video_pad|>", "\u{F0E06}"),
];

/// Tool-call/tool-response literals and their private-use marks
/// (`TOOL_LITERAL_TAGS`).
pub const TOOL_LITERAL_TAGS: [(&str, &str); 4] = [
    ("</tool_call>", "\u{F0E07}"),
    ("<tool_call>", "\u{F0E08}"),
    ("<tool_response>", "\u{F0E09}"),
    ("</tool_response>", "\u{F0E0A}"),
];

/// First code point reserved for control-token marks (`CONTROL_MARK0`).
pub const CONTROL_MARK0: u32 = 0xF0E10;

/// reference's default `terminal/serve/chat_template.jinja` at baseline
/// `4f07a6b18` (the checked-out main also has the same file). Embedded so the
/// Jinja path works offline without a model pack.
pub const BITINF_CHAT_TEMPLATE: &str = r####"{%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain images.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif 'video' in item or item.type == 'video' %}
                {%- if is_system_content %}
                    {{- raise_exception('System message cannot contain videos.') }}
                {%- endif %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}
            {%- elif 'text' in item %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type.') }}
    {%- endif %}
{%- endmacro %}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- set sysns = namespace(count=0, text='') %}
{%- for message in messages %}
    {%- if sysns.count == loop.index0 and (message.role == 'system' or message.role == 'developer') %}
        {%- set sys_content = render_content(message.content, false, true)|trim %}
        {%- if sys_content %}
            {%- set sysns.text = sysns.text + ('\n' if sysns.text else '') + sys_content %}
        {%- endif %}
        {%- set sysns.count = sysns.count + 1 %}
    {%- endif %}
{%- endfor %}
{%- set num_sys = sysns.count %}
{%- set merged_system = sysns.text %}
{%- set reasoning_instructions = '' %}
{%- if enable_thinking is undefined or enable_thinking is true %}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
    {%- if resolved_reasoning_effort == 'high' %}
        {%- set resolved_reasoning_effort = 'xhigh' %}
    {%- endif %}
    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}
    {%- endif %}
    {%- if resolved_reasoning_effort == 'xhigh' %}
        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' %}
    {%- elif resolved_reasoning_effort == 'low' %}
        {%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' %}
    {%- endif %}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\n' }}
    {%- if reasoning_instructions %}
        {{- reasoning_instructions + '\n\n' }}
    {%- endif %}
    {{- "# Tools\n\nYou have access to the following functions:\n\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>' }}
    {%- if merged_system %}
        {{- '\n\n' + merged_system }}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if merged_system %}
        {{- '<|im_start|>system\n' + (reasoning_instructions + '\n\n' if reasoning_instructions else '')  + merged_system + '<|im_end|>\n' }}
    {%- elif reasoning_instructions %}
        {{- '<|im_start|>system\n' + reasoning_instructions + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content, false)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if loop.index0 >= num_sys %}
    {%- set content = render_content(message.content, true)|trim %}
    {%- if message.role == "system" or message.role == "developer" %}
        {{- raise_exception('System message must be at the beginning.') }}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if tool_call.name is not defined or tool_call.name is none %}
                    {{- raise_exception('Tool call is missing a function name.') }}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\n\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- else %}
                        {{- '<tool_call>\n<function=' + tool_call.name + '>\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\n<tool_call>\n<function=' + tool_call.name + '>\n' }}
                {%- endif %}
                {%- if tool_call.arguments is mapping %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\n' }}
                        {%- set args_value = args_value | string if args_value is string else args_value | tojson | safe %}
                        {{- args_value }}
                        {{- '\n</parameter>\n' }}
                    {%- endfor %}
                {%- elif tool_call.arguments is string %}
                    {%- if tool_call.arguments|trim %}
                        {{- raise_exception('Tool call arguments for function "' + (tool_call.name | string) + '" were passed as a JSON string. Parse them into an object before calling apply_chat_template.') }}
                    {%- endif %}
                {%- elif tool_call.arguments is defined and tool_call.arguments is not none %}
                    {{- raise_exception('Tool call arguments for function "' + (tool_call.name | string) + '" must be an object/mapping or a JSON string.') }}
                {%- endif %}
                {{- '</function>\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}
{#- Unsloth fixes - developer role, merged system messages, tool calling #}"####;

/// reference `tests/data/qwen4/chat_template.jinja` (embedded for offline family-dialect rendering).
pub const BITINF_QWEN4_TEMPLATE: &str = r####"{#- Qwen4 Jinja chat template for compatibility only. Deliberate omissions:
    - tool-result ordering is limited to text-only runs with explicit tool_call_id.
      Media runs keep input order: HF collects media before rendering this template.
      Missing/null tool_call_id never falls back to id: newer HF versions strip null
      fields before rendering, so these cases cannot be distinguished here.
      For full Python ordering semantics, reorder messages before media collection.
    - tool_calls[].function.arguments is only read as a dict; other types cause exceptions.
    - no anti-injection: the encoder tokenizes data with allow_special=false, so message
      text can never become a control token. A flat string cannot express that, and
      re-tokenizing it does not reproduce the encoder's token ids -- use the Qwen4
      tokenizer's apply_chat_template(tokenize=True) for exact ids.
    - the generation blocks (return_assistant_tokens_mask) cover a whole assistant
      body; the encoder additionally masks out media placeholders inside it.
-#}
{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') == 'text' -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- elif item.get('type') in ('image', 'image_url') -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('video', 'video_url') -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('audio', 'audio_url') -%}
                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}
            {%- else -%}
                {{- raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_reasoning(reasoning) -%}
    {%- if reasoning is string -%}
        {{- reasoning -}}
    {%- elif reasoning is iterable and reasoning is not mapping -%}
        {%- for item in reasoning -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') in (none, 'text') -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- else -%}
                {{- item | tojson -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif reasoning is not none -%}
        {{- reasoning | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tools(tools) -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
    {%- for tool in tools -%}
        {%- if tool is not mapping -%}
            {{- raise_exception('Unexpected tool spec ' ~ tool ~ '. Expected a function schema dict.') -}}
        {%- elif tool.get('type') == 'function' and 'function' in tool -%}
            {{- tool | tojson -}}
        {%- elif 'function' in tool -%}
            {{- ({'type': 'function', 'function': tool['function']}) | tojson -}}
        {%- else -%}
            {{- ({'type': 'function', 'function': tool}) | tojson -}}
        {%- endif -%}
        {{- '\n' -}}
    {%- endfor -%}
    {{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n' -}}
    {{- '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- if tool_call.function is mapping -%}
            {%- set name = tool_call.function.get('name', '') -%}
            {%- set arguments = tool_call.function.get('arguments') -%}
        {%- else -%}
            {%- set name = tool_call.get('name', '') -%}
            {%- set arguments = tool_call.get('arguments') -%}
        {%- endif -%}
        {{- '<tool_call>\n<function=' ~ name ~ '>\n' -}}
        {%- if arguments is mapping -%}
            {%- for arg_name, arg_value in arguments | items -%}
                {{- '<parameter=' ~ (arg_name if arg_name is string else arg_name | tojson) ~ '>\n' -}}
                {{- arg_value if arg_value is string else arg_value | tojson -}}
                {{- '\n</parameter>\n' -}}
            {%- endfor -%}
        {%- elif arguments is not none and (arguments is not string or (arguments | trim) != '')  -%}
            {{- raise_exception('Unexpected argument types. Expected dict.') -}}
        {%- endif -%}
        {{- '</function>\n</tool_call>' -}}
    {%- endfor -%}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}
    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
    {{- '\n\n' -}}
    {{- render_tools(tools) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{#- Sort text-only tool-result runs only when every explicit tool_call_id resolves. -#}
{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}
{%- for message in messages + [none] -%}
    {%- if message is none or message.get('role') != 'tool' -%}
        {%- if not order.unresolved -%}
            {%- set order.pending = order.pending | sort(attribute='position') -%}
        {%- endif -%}
        {%- for item in order.pending -%}
            {%- set order.messages = order.messages + [item.message] -%}
        {%- endfor -%}
        {%- set order.pending = [] -%}
        {%- set order.unresolved = false -%}
        {%- if message is not none -%}
            {%- if message.get('role') == 'assistant' -%}
                {%- set order.call_ids = [] -%}
                {%- for call in message.get('tool_calls') or [] -%}
                    {%- if call is mapping and call.get('id') is not none -%}
                        {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- endif -%}
            {%- set order.messages = order.messages + [message] -%}
        {%- endif -%}
    {%- else -%}
        {#- Do not reorder media independently of the processor's already-collected inputs. -#}
        {%- set content = message.get('content') -%}
        {%- if content is iterable and content is not string and content is not mapping -%}
            {%- for part in content -%}
                {%- if part is not string and (part is not mapping or part.get('type') != 'text') -%}
                    {%- set order.unresolved = true -%}
                {%- endif -%}
            {%- endfor -%}
        {%- elif content is not none and content is not string -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set cid = message.get('tool_call_id') -%}
        {%- set match = namespace(position=none) -%}
        {%- for call_id in order.call_ids -%}
            {%- if cid is not none and call_id == (cid | string) and match.position is none -%}
                {%- set match.position = loop.index0 -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if match.position is none -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}
    {%- endif -%}
{%- endfor -%}
{%- set messages = order.messages -%}
{#- with preserve_thinking=false, reasoning survives only on and after the last user turn -#}
{%- set ns = namespace(last_user=-1) -%}
{%- if not preserve_thinking -%}
    {%- for message in messages -%}
        {%- if message.get('role') == 'user' -%}
            {%- set ns.last_user = loop.index0 -%}
        {%- endif -%}
    {%- endfor -%}
{%- endif -%}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' + role + '\n' + render_content(message.get('content')) + '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}
            {%- set reasoning = '' -%}
        {%- elif 'reasoning_content' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning_content']) | trim -%}
        {%- elif 'reasoning' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning']) | trim -%}
        {%- else -%}
            {%- set reasoning = '' -%}
        {%- endif -%}
        {%- set content = render_content(message.get('content')) | trim -%}
        {{- '<|im_start|>assistant\n<think>' -}}
        {#- Keep prefilled tags outside the assistant loss mask. -#}
        {%- if effort == 'off' and not reasoning -%}
            {{- '</think>' -}}
            {%- set think_completion = '' -%}
        {%- else -%}
            {%- set think_completion = reasoning + '</think>' -%}
        {%- endif -%}
        {%- generation -%}
        {{- think_completion + content -}}
        {%- if message.get('tool_calls') -%}
            {{- render_tool_calls(message['tool_calls']) -}}
        {%- endif -%}
        {{- '<|im_end|>' -}}
        {%- endgeneration -%}
        {{- '\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\n' + render_content(message.get('content')) + '\n<|im_end|>\n' -}}
    {%- else -%}
        {{- raise_exception('Unexpected message role ' ~ message.get('role') ~ '. Supported roles are system, developer, user, assistant and tool.') -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%}
"####;

/// reference `tests/data/hy4/chat_template.jinja` (embedded for offline family-dialect rendering).
pub const BITINF_HY4_TEMPLATE: &str = r####"{#- ----------‑‑‑ special token variables ‑‑‑---------- -#}
{%- set HYTK = ':opensource' %}
{%- set hy_start_token = '<｜hy_start{}｜>'.format(HYTK) %}
{%- set hy_middle_token = '<｜hy_middle{}｜>'.format(HYTK) %}
{%- set hy_end_token = '<｜hy_end{}｜>'.format(HYTK) %}
{%- set image_start_token = '<｜hy_image▁start{}｜>'.format(HYTK) %}
{%- set image_pad_token = '<｜hy_image▁pad{}｜>'.format(HYTK) %}
{%- set image_end_token = '<｜hy_image▁end{}｜>'.format(HYTK) %}
{%- set video_start_token = '<｜hy_video▁start{}｜>'.format(HYTK) %}
{%- set video_pad_token = '<｜hy_video▁pad{}｜>'.format(HYTK) %}
{%- set video_end_token = '<｜hy_video▁end{}｜>'.format(HYTK) %}
{%- set think_begin_token = '<think{}>'.format(HYTK) %}
{%- set think_end_token = '</think{}>'.format(HYTK) %}
{%- set toolcalls_begin_token = '<tool_calls{}>'.format(HYTK) %}
{%- set toolcalls_end_token = '</tool_calls{}>'.format(HYTK) %}
{%- set toolcall_begin_token = '<tool_call{}>'.format(HYTK) %}
{%- set toolcall_end_token = '</tool_call{}>'.format(HYTK) %}
{%- set argkey_begin_token = '<arg_key{}>'.format(HYTK) %}
{%- set argkey_end_token = '</arg_key{}>'.format(HYTK) %}
{%- set argvalue_begin_token = '<arg_value{}>'.format(HYTK) %}
{%- set argvalue_end_token = '</arg_value{}>'.format(HYTK) %}
{%- set toolresponse_begin_token = '<tool_response{}>'.format(HYTK) %}
{%- set toolresponse_end_token = '</tool_response{}>'.format(HYTK) %}
{%- set reasoning_mode_token = '<｜reasoning_mode{}｜>'.format(HYTK) %}

{#- ----------‑‑‑ hyperparameters variables ‑‑‑---------- -#}
{%- if not add_generation_prompt is defined %}
    {%- set add_generation_prompt = false %}
{%- endif %}
{%- if not preserved_thinking is defined %}
    {%- if not tools %}
        {%- set preserved_thinking = false %}
    {%- else %}
        {%- set preserved_thinking = true %}
    {%- endif %}
{%- endif %}

{%- if not reasoning_effort is defined %}
    {%- set reasoning_effort = 'high' %}
{%- elif reasoning_effort not in ['max', 'high', 'no_think'] %}
    {%- if reasoning_effort is none %}
        {{- raise_exception('reasoning_effort error : None, should be no_think/high/max') }}
    {%- else %}
        {{- raise_exception('reasoning_effort error : ' + reasoning_effort + ', should be no_think/high/max') }}
    {%- endif %}
{%- endif %}

{%- if fallback_strategy is defined and fallback_strategy == 'reasoning_toolcall_retry' %}
    {%- set reasoning_effort = 'high' %}
    {%- set add_generation_prompt = false %}
{%- endif %}
{%- if not raw_last_assistant is defined %}
    {%- set raw_last_assistant = false %}
{%- endif %}
{%- if not add_vision_id is defined %}
    {%- set add_vision_id = false %}
{%- endif %}
{%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}

{%- macro tool_to_json(tool) -%}
    {%- set ns_tool = namespace(first=true) -%}
    {{- '{' -}}
    {%- for k, v in tool.items() -%}
        {%- if k != 'defer_loading' and k != 'strict' -%}
            {%- if not ns_tool.first -%}{{- ', ' -}}{%- endif -%}
            {%- set ns_tool.first = false -%}
            {{- '"' ~ k ~ '": ' ~ (v | tojson(ensure_ascii=False)) -}}
        {%- endif -%}
    {%- endfor -%}
    {{- '}' -}}
{%- endmacro -%}

{%- macro render_content(content, do_vision_count=true, is_system_content=false) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is mapping and item.type == 'text' -%}
                {{- item.text -}}
            {%- elif item is mapping and ('image' in item or 'image_url' in item or item.type in ['image', 'image_url']) -%}
                {%- if is_system_content -%}
                    {{- raise_exception('System message cannot contain images.') -}}
                {%- endif -%}
                {%- if do_vision_count -%}
                    {%- set image_count.value = image_count.value + 1 -%}
                {%- endif -%}
                {%- if add_vision_id -%}
                    {{- 'Picture ' ~ image_count.value ~ ': ' -}}
                {%- endif -%}
                {{- image_start_token ~ image_pad_token ~ image_end_token -}}
            {%- elif item is mapping and ('video' in item or 'video_url' in item or item.type in ['video', 'video_url']) -%}
                {%- if is_system_content -%}
                    {{- raise_exception('System message cannot contain videos.') -}}
                {%- endif -%}
                {%- if do_vision_count -%}
                    {%- set video_count.value = video_count.value + 1 -%}
                {%- endif -%}
                {%- if add_vision_id -%}
                    {{- 'Video ' ~ video_count.value ~ ': ' -}}
                {%- endif -%}
                {{- video_start_token ~ video_pad_token ~ video_end_token -}}
            {%- elif item is string -%}
                {{- item -}}
            {%- else -%}
                {{- item | string -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is none -%}
        {{- '' -}}
    {%- else -%}
        {{- content | string -}}
    {%- endif -%}
{%- endmacro -%}

{%- macro render_tools_prompt() -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.' -}}
    {{- '\n\nYou are provided with function signatures within <tools></tools> XML tags:' -}}
    {{- '\n<tools>\n' -}}
    {%- set tool_ns = namespace(first=true) -%}
    {%- for tool in tools -%}
        {%- set t = tool['function'] if tool is mapping and 'function' in tool else tool -%}
        {%- if t.defer_loading is not defined or not t.defer_loading -%}
            {%- if not tool_ns.first -%}{{- '\n' -}}{%- endif -%}
            {%- set tool_ns.first = false -%}
            {{- tool_to_json(t) -}}
        {%- endif -%}
    {%- endfor -%}
    {{- '\n</tools>\n\n' -}}
    {{- 'For function call returns, you should first print ' ~ toolcalls_begin_token -}}
    {{- '\nFor each function call, you should return object like:\n' -}}
    {{- toolcall_begin_token ~ '{function-name}' -}}
    {{- argkey_begin_token ~ '{arg-key-1}' ~ argkey_end_token -}}
    {{- argvalue_begin_token ~ '{arg-value-1}' ~ argvalue_end_token -}}
    {{- argkey_begin_token ~ '{arg-key-2}' ~ argkey_end_token -}}
    {{- argvalue_begin_token ~ '{arg-value-2}' ~ argvalue_end_token -}}
    {{- '...' -}}
    {{- toolcall_end_token -}}
    {{- '\nAt the end of function call returns, you should print ' ~ toolcalls_end_token -}}
{%- endmacro -%}

{#- adjacent tool_search_output parts share one <tools> block, so a tool search result has the same shape as the tools prompt -#}
{%- macro render_tool_response(message) -%}
    {%- set content = message['content'] -%}
    {{- toolresponse_begin_token -}}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- set tools_ns = namespace(open=false) -%}
        {%- for item in content -%}
            {%- set is_search_output = item is mapping and item.type is defined and item.type == 'tool_search_output' -%}
            {%- if is_search_output and not tools_ns.open -%}
                {{- '<tools>\n' -}}
                {%- set tools_ns.open = true -%}
            {%- elif not is_search_output and tools_ns.open -%}
                {{- '</tools>' -}}
                {%- set tools_ns.open = false -%}
            {%- endif -%}
            {%- if is_search_output -%}
                {%- if item.tools is defined and item.tools is iterable -%}
                    {%- for tool in item.tools -%}
                        {%- set t = tool['function'] if tool is mapping and 'function' in tool else tool -%}
                        {{- tool_to_json(t) ~ '\n' -}}
                    {%- endfor -%}
                {%- endif -%}
            {%- elif item is mapping and item.output is defined -%}
                {{- render_content(item.output) -}}
            {%- else -%}
                {{- render_content([item]) -}}
            {%- endif -%}
        {%- endfor -%}
        {%- if tools_ns.open -%}
            {{- '</tools>' -}}
        {%- endif -%}
    {%- else -%}
        {{- render_content(content) -}}
    {%- endif -%}
    {{- toolresponse_end_token -}}
{%- endmacro -%}

{#- consecutive tool messages are clustered into a single tool message whose content is the list of the original tool messages; the result is written to merged_ns.messages (a macro cannot return a list) -#}
{%- set merged_ns = namespace(messages=[]) %}
{%- macro merge_tool_responses(messages) -%}
    {%- set merge_ns = namespace(result=[], cluster=[]) -%}
    {%- for message in messages -%}
        {%- if message['role'] == 'tool' -%}
            {%- set merge_ns.cluster = merge_ns.cluster + [message] -%}
        {%- else -%}
            {%- if merge_ns.cluster -%}
                {%- set merge_ns.result = merge_ns.result + [{'role': 'tool', 'content': merge_ns.cluster}] -%}
                {%- set merge_ns.cluster = [] -%}
            {%- endif -%}
            {%- set merge_ns.result = merge_ns.result + [message] -%}
        {%- endif -%}
    {%- endfor -%}
    {%- if merge_ns.cluster -%}
        {%- set merge_ns.result = merge_ns.result + [{'role': 'tool', 'content': merge_ns.cluster}] -%}
    {%- endif -%}
    {%- set merged_ns.messages = merge_ns.result -%}
{%- endmacro -%}

{#- render one tool cluster, reordered to follow the tool_call order of the preceding assistant turn; any missing / ambiguous id falls back to the original tool message order for the whole cluster -#}
{%- macro render_tool_responses(tool_messages, tool_call_ids) -%}
    {%- set order_ns = namespace(ordered=[], matched=true) -%}
    {%- if tool_call_ids and tool_call_ids | length == tool_messages | length -%}
        {%- for tool_call_id in tool_call_ids -%}
            {%- set hit_ns = namespace(count=0, message=none) -%}
            {%- for tool_message in tool_messages -%}
                {%- set message_id = tool_message['tool_call_id'] if tool_message['tool_call_id'] is defined else tool_message['id'] -%}
                {%- if message_id is defined and message_id == tool_call_id -%}
                    {%- set hit_ns.count = hit_ns.count + 1 -%}
                    {%- set hit_ns.message = tool_message -%}
                {%- endif -%}
            {%- endfor -%}
            {%- if hit_ns.count == 1 -%}
                {%- set order_ns.ordered = order_ns.ordered + [hit_ns.message] -%}
            {%- else -%}
                {%- set order_ns.matched = false -%}
            {%- endif -%}
        {%- endfor -%}
    {%- else -%}
        {%- set order_ns.matched = false -%}
    {%- endif -%}
    {%- for tool_message in (order_ns.ordered if order_ns.matched else tool_messages) -%}
        {{- render_tool_response(tool_message) -}}
    {%- endfor -%}
{%- endmacro -%}

{%- set _ = merge_tool_responses(messages) %}
{%- set normed_messages = merged_ns.messages %}

{%- set ns = namespace(last_user_index=-1, has_leading_system=false) %}
{%- if normed_messages and normed_messages[0].role == 'system' %}
    {%- set ns.has_leading_system = true %}
{%- endif %}
{%- for message in normed_messages %}
    {%- if message['role'] == 'user' %}
        {%- set ns.last_user_index = loop.index0 %}
    {%- endif %}
{%- endfor %}

{#- no leading system: synthesize one for tools and/or reasoning_mode -#}
{%- if not ns.has_leading_system %}
    {{- hy_start_token ~ 'system' ~ hy_middle_token -}}
    {%- if tools %}
        {{- render_tools_prompt() -}}
    {%- endif %}
    {{- reasoning_mode_token ~ 'reasoning_effort:' ~ reasoning_effort -}}
    {{- hy_end_token -}}
{%- endif %}

{%- set last_ns = namespace(last_is_assistant=false) %}
{%- set prev_ns = namespace(tool_call_ids=[]) %}
{%- for message in normed_messages %}
    {%- if message['role'] == 'system' %}
        {{- hy_start_token ~ 'system' ~ hy_middle_token -}}
        {#- tools / reasoning_mode only attach to the leading system (messages[0]) -#}
        {%- if loop.first %}
            {%- if tools %}
                {{- render_tools_prompt() -}}
            {%- endif %}
            {%- set content = render_content(message['content']) -%}
            {%- if tools and content -%}
                {{- '\n\n' -}}
            {%- endif -%}
            {{- content -}}
            {{- reasoning_mode_token ~ 'reasoning_effort:' ~ reasoning_effort -}}
        {%- else %}
            {{- render_content(message['content']) -}}
        {%- endif %}
        {{- hy_end_token -}}
    {%- elif message['role'] == 'user' %}
        {{- hy_start_token ~ 'user' ~ hy_middle_token -}}
        {{- render_content(message['content']) -}}
        {{- hy_end_token -}}
    {%- elif message['role'] == 'assistant' %}
        {%- set content_body = render_content(message['content']) -%}
        {#- 'reasoning' takes precedence, fall back to 'reasoning_content' when it is empty -#}
        {%- set reasoning_text = '' %}
        {%- if message['reasoning'] is defined and message['reasoning'] is string and message['reasoning'] %}
            {%- set reasoning_text = message['reasoning'] %}
        {%- elif message['reasoning_content'] is defined and message['reasoning_content'] is string and message['reasoning_content'] %}
            {%- set reasoning_text = message['reasoning_content'] %}
        {%- endif %}
        {#- no_think overrides preserved_thinking: history is always emitted with empty think tags -#}
        {%- if reasoning_effort != 'no_think' and (preserved_thinking or loop.index0 > ns.last_user_index) and reasoning_text %}
            {%- set content = think_begin_token ~ reasoning_text ~ think_end_token ~ content_body %}
        {%- else %}
            {%- set content = think_begin_token ~ think_end_token ~ content_body %}
        {%- endif %}
        {{- hy_start_token ~ 'assistant' ~ hy_middle_token -}}
        {%- if message['tool_calls'] is defined and message['tool_calls'] %}
            {#- remember the tool_call ids of this turn to order the following tool responses; an incomplete id set means "do not reorder" -#}
            {%- set ids_ns = namespace(ids=[], complete=true) %}
            {%- for tool in message['tool_calls'] %}
                {%- set tool_call_id = tool['id'] if tool['id'] is defined and tool['id'] else tool['tool_call_id'] %}
                {%- if tool_call_id is defined and tool_call_id %}
                    {%- set ids_ns.ids = ids_ns.ids + [tool_call_id] %}
                {%- else %}
                    {%- set ids_ns.complete = false %}
                {%- endif %}
            {%- endfor %}
            {%- set prev_ns.tool_call_ids = ids_ns.ids if ids_ns.complete else [] %}
            {{- content -}}
            {{- toolcalls_begin_token -}}
            {%- for tool in message['tool_calls'] -%}
                {%- set func = tool['function'] if tool is mapping and 'function' in tool else tool -%}
                {%- set arguments = func['arguments'] -%}
                {{- toolcall_begin_token ~ func['name'] -}}
                {%- for key, value in arguments.items() -%}
                    {{- argkey_begin_token ~ key ~ argkey_end_token -}}
                    {%- if value is not string -%}
                        {%- set value = value | tojson(ensure_ascii=False) -%}
                    {%- endif -%}
                    {{- argvalue_begin_token ~ value ~ argvalue_end_token -}}
                {%- endfor -%}
                {{- toolcall_end_token -}}
            {%- endfor -%}
            {{- toolcalls_end_token -}}
        {%- else %}
            {%- if loop.last and raw_last_assistant %}
                {{- content_body -}}
            {%- else %}
                {{- content -}}
            {%- endif %}
        {%- endif %}
        {#- continuation / prefill: last assistant is still open, do not close with hy_end -#}
        {%- if not (loop.last and raw_last_assistant) and not (loop.last and fallback_strategy is defined and fallback_strategy == 'reasoning_toolcall_retry') %}
            {{- hy_end_token -}}
        {%- endif %}
    {%- elif message['role'] == 'tool' %}
        {{- hy_start_token ~ 'tool' ~ hy_middle_token -}}
        {{- render_tool_responses(message['content'], prev_ns.tool_call_ids) -}}
        {{- hy_end_token -}}
    {%- else %}
        {{- hy_start_token ~ message['role'] ~ hy_middle_token -}}
        {{- render_content(message['content']) -}}
        {{- hy_end_token -}}
    {%- endif %}
    {%- if message['role'] != 'assistant' or not (message['tool_calls'] is defined and message['tool_calls']) %}
        {%- set prev_ns.tool_call_ids = [] %}
    {%- endif %}
    {%- if loop.last and message['role'] == 'assistant' %}
        {%- set last_ns.last_is_assistant = true %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {%- if not last_ns.last_is_assistant %}
        {%- if reasoning_effort == 'no_think' %}
            {{- hy_start_token ~ 'assistant' ~ hy_middle_token ~ think_begin_token ~ think_end_token -}}
        {%- else %}
            {{- hy_start_token ~ 'assistant' ~ hy_middle_token ~ think_begin_token -}}
        {%- endif %}
    {%- endif %}
{%- endif %}
"####;

/// reference `tests/data/ling32/chat_template.jinja` (embedded for offline family-dialect rendering).
pub const BITINF_LING32_TEMPLATE: &str = r####"{#- Bailing V3 unified chat template -#}
{#- Supports: multimodal content, enable_thinking, preserved thinking, tool calling, add_vision_id -#}

{#- ==================== thinking normalization ==================== -#}
{%- if enable_thinking is not defined %}
    {%- set enable_thinking = true %}
{%- endif %}
{%- if enable_thinking %}
    {%- set thinking_instruction = 'detailed thinking on' %}
{%- else %}
    {%- set thinking_instruction = 'detailed thinking off' %}
{%- endif %}

{#- ==================== preserved thinking normalization ==================== -#}
{%- if preserve_thinking is not defined %}
    {%- set preserve_thinking = true %}
{%- endif %}

{#- ==================== vision / video counters ==================== -#}
{%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}

{#- ==================== render_content macro ==================== -#}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- set item_type = item.type if item.type is defined else '' %}
            {%- if item_type == 'image' or (not item_type and ('image' in item or 'image_url' in item)) %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id is defined and add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif item_type == 'video' or (not item_type and 'video' in item) %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id is defined and add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|video_start|><|video_pad|><|video_end|>' }}
            {%- elif item_type == 'text' or (not item_type and 'text' in item) %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content list: each item must have type image/video/text.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type: expected string, list, or none.') }}
    {%- endif %}
{%- endmacro %}

{#- ==================== messages guard ==================== -#}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}

{#- ==================== system message ==================== -#}
{{- '<role>SYSTEM</role>' }}
{%- set has_thinking_instruction = false %}
{%- if messages[0].role == 'system' %}
    {%- set system_content = render_content(messages[0].content, false, true) %}
    {%- if 'detailed thinking on' in system_content or 'detailed thinking off' in system_content %}
        {%- set has_thinking_instruction = true %}
    {%- endif %}
    {{- system_content }}
    {%- if (tools or not has_thinking_instruction) and system_content and system_content[-1] != '\n' %}
        {{- '\n' }}
    {%- endif %}
{%- endif %}
{%- if tools %}
    {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n" }}
{%- endif %}
{%- if not has_thinking_instruction %}
    {{- thinking_instruction }}
{%- endif %}
{{- '<|role_end|>' }}

{#- ==================== multi_step_tool: find last real user query ==================== -#}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set user_content = render_content(message.content, false) %}
        {%- if not(user_content.startswith('<tool_response>') and user_content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}

{#- ==================== message loop ==================== -#}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {%- set content = render_content(message.content, true) %}
        {{- '<role>HUMAN</role>' + content + '<|role_end|>' }}
    {%- elif message.role == "system" %}
        {%- if not loop.first %}
            {%- set content = render_content(message.content, true, true) %}
            {{- '<role>SYSTEM</role>' + content + '<|role_end|>' }}
        {%- endif %}
    {%- elif message.role == "assistant" %}
        {%- set content = render_content(message.content, true) %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string and message.reasoning_content != '' %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- if preserve_thinking or loop.index0 > ns.last_query_index %}
            {%- if reasoning_content != '' %}
                {{- '<role>ASSISTANT</role>' + '\n<think>' + reasoning_content.strip('\n') + '</think>' + content.lstrip('\n') }}
            {%- else %}
                {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
            {%- endif %}
        {%- else %}
            {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- set tc = tool_call %}
                {%- if tool_call.function %}
                    {%- set tc = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>' + tc.name }}
                {%- set _args = tc.arguments %}
                {%- for k, v in _args.items() %}
                    {{- '\n<arg_key>' + k + '</arg_key>' }}
                    {{- '\n<arg_value>' }}
                    {%- if v is string %}
                        {{- v }}
                    {%- else %}
                        {{- v | tojson(ensure_ascii=False) }}
                    {%- endif %}
                    {{- '</arg_value>' }}
                {%- endfor %}
                {{- '\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|role_end|>' }}
    {%- elif message.role == "tool" %}
        {%- set content = render_content(message.content, true) %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<role>OBSERVATION</role>' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|role_end|>' }}
        {%- endif %}
    {%- else %}
        {%- set content = render_content(message.content, true) %}
        {{- '<role>' + message.role + '</role>' + content + '<|role_end|>' }}
    {%- endif %}
{%- endfor %}

{#- ==================== generation prompt ==================== -#}
{%- if add_generation_prompt %}
    {{- '<role>ASSISTANT</role>' }}
    {%- if enable_thinking %}
        {{- '\n<think>' }}
    {%- else %}
        {{- '\n<think></think>' }}
    {%- endif %}
{%- endif %}
"####;

/// reference `tests/data/inkling/chat_template.jinja` (embedded for offline family-dialect rendering).
pub const BITINF_INKLING2_TEMPLATE: &str = r####"{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}

{%- macro emit_thinking_effort() -%}
    {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
    {%- if eff is string -%}
        {%- set key = eff | trim -%}
        {%- if key not in effort_map -%}
            {{- raise_exception("Unknown reasoning_effort: " ~ eff) -}}
        {%- endif -%}
        {%- set num = effort_map[key] -%}
    {%- else -%}
        {%- set num = eff | float -%}
    {%- endif -%}
    {%- if num < 0.0 or num > 0.99 -%}
        {{- raise_exception("reasoning_effort must be in [0.0, 0.99]") -}}
    {%- endif -%}
    {{- "<|message_system|><|content_text|>Thinking effort level: " -}}
    {%- if num == 0.0 -%}0{%- else -%}{{ num }}{%- endif -%}
    {{- "<|end_message|>" -}}
{%- endmacro -%}

{%- if tools -%}
    {%- set tool_state = namespace(specs=[]) -%}
    {%- for tool in tools -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- set spec = {
            "description": (fn.description if fn.description is defined and fn.description else ""),
            "name": fn.name,
            "parameters": (fn.parameters if fn.parameters is defined and fn.parameters else {}),
            "type": (tool.type if tool.type is defined and tool.type else "function"),
        } -%}
        {%- set tool_state.specs = tool_state.specs + [spec] -%}
    {%- endfor -%}
    {{- "<|message_system|>tool_declare<|content_xml|>" -}}
    {{- tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) -}}
    {{- "<|end_message|>" -}}
{%- endif -%}

{%- set state = namespace(effort_emitted=false) -%}
{%- for message in messages -%}
    {%- if message.role not in role_token -%}
        {{- raise_exception("Unknown message role: " ~ message.role) -}}
    {%- endif -%}
    {%- if not state.effort_emitted and message.role != "system" -%}
        {{- emit_thinking_effort() -}}
        {%- set state.effort_emitted = true -%}
    {%- endif -%}

    {%- set header = namespace(text=role_token[message.role]) -%}
    {%- if message.role == "tool" -%}
        {%- if message.name is defined and message.name -%}
            {%- set header.text = header.text ~ message.name -%}
        {%- elif message.tool_call_id is defined and message.tool_call_id -%}
            {%- for prev in messages -%}
                {%- if prev.role == "assistant" and prev.tool_calls -%}
                    {%- for tc in prev.tool_calls -%}
                        {%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}
                            {%- set header.text = header.text ~ tc.function.name -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
    {%- elif message.role == "assistant" and message.name is defined and message.name -%}
        {%- set header.text = header.text ~ message.name -%}
    {%- endif -%}
    {%- set rtok = header.text -%}
    {%- set rendered -%}

    {%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}
        {{- rtok ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
    {%- endif -%}

    {%- if message.content is string and (message.content or not (message.role == "assistant" and (message.tool_calls or message.reasoning_content))) -%}
        {{- rtok ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
    {%- elif message.content -%}
        {%- for part in message.content -%}
            {%- if part is string -%}
                {{- rtok ~ "<|content_text|>" ~ part ~ "<|end_message|>" -}}
            {%- elif part.type is not defined or part.type in ("text", "input_text") -%}
                {%- set text_part = (part.text if part.text is defined and part.text is string else "") -%}
                {{- rtok ~ "<|content_text|>" ~ text_part ~ "<|end_message|>" -}}
            {%- elif part.type in ("image", "input_image", "image_url") -%}
                {%- if message.role not in ("user", "tool") -%}
                    {{- raise_exception("Image content is only supported for user and tool messages") -}}
                {%- endif -%}
                {{- rtok ~ "<|content_image|><|unused_200054|><|end_message|>" -}}
            {%- elif part.type in ("audio", "input_audio", "audio_url") -%}
                {{- raise_exception("Inkling 2 does not accept audio input") -}}
            {%- else -%}
                {{- raise_exception("Unsupported content part type: " ~ part.type) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}

    {%- if message.role == "assistant" and message.tool_calls -%}
        {%- for tc in message.tool_calls -%}
            {%- set fn = tc.function -%}
            {%- if fn.name is not defined or fn.name is not string -%}
                {{- raise_exception("tool call function name must be a string") -}}
            {%- endif -%}
            {%- if message.name is defined and message.name and message.name != fn.name -%}
                {{- raise_exception("assistant name " ~ message.name ~ " does not match its tool call " ~ fn.name) -}}
            {%- endif -%}
            {%- set args = fn.arguments if fn.arguments is defined and fn.arguments else {} -%}
            {%- if args is string -%}
                {{- raise_exception("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream") -}}
            {%- endif -%}
            {%- if args is not mapping -%}
                {{- raise_exception("tool call arguments must be an object") -}}
            {%- endif -%}
            {{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}
            {{- '{"name":' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ ',"args":' -}}
            {{- "{" -}}
            {%- for key, value in args | dictsort(case_sensitive=true) -%}
                {{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}
                {%- if not loop.last -%},{%- endif -%}
            {%- endfor -%}
            {{- "}}<|end_message|>" -}}
        {%- endfor -%}
    {%- endif -%}

    {%- if message.role == "assistant" -%}
        {{- "<|content_model_end_sampling|>" -}}
    {%- endif -%}
    {%- endset -%}
    {%- if message.role == "assistant" -%}
        {%- generation -%}{{- rendered -}}{%- endgeneration -%}
    {%- else -%}
        {{- rendered -}}
    {%- endif -%}
{%- endfor -%}

{%- if not state.effort_emitted -%}
    {{- emit_thinking_effort() -}}
{%- endif -%}
"####;

/// A request/template error. `InvalidRequest` corresponds to reference's
/// `ValueError` validation paths, `Render` to the template's
/// `raise_exception(...)` refusals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateError {
    InvalidRequest(String),
    Render(String),
    /// The model's final structured answer failed validation.
    Structured(String),
}

impl TemplateError {
    fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidRequest(message.into())
    }

    fn render(message: impl Into<String>) -> Self {
        Self::Render(message.into())
    }

    /// The error message text.
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidRequest(message) | Self::Render(message) | Self::Structured(message) => {
                message
            }
        }
    }
}

impl fmt::Display for TemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for TemplateError {}

/// Options accepted by [`render_chat_template`].
///
/// `enable_thinking: None`, like Jinja's undefined value, means thinking is
/// on and the default reasoning-effort sentence is emitted. `Some(false)`
/// suppresses both the sentence and the assistant's pre-opened reasoning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderOptions {
    /// Append `<|im_start|>assistant\n...` after the last message (default true).
    pub add_generation_prompt: bool,
    /// `enable_thinking`: `None` (undefined/on) or `Some(true)` render with
    /// thinking; `Some(false)` renders thinking-off output.
    pub enable_thinking: Option<bool>,
    /// `reasoning_effort`: `None` defaults to `xhigh`; `high` maps to `xhigh`.
    pub reasoning_effort: Option<String>,
    /// Optional `thinking_mode` request value (Hy4/Ling client spelling).
    pub thinking_mode: Option<String>,
    /// `preserve_thinking`: `None`/`Some(true)` keeps the `<think>` block on
    /// every assistant turn; `Some(false)` omits it on turns at or before the
    /// last real user query.
    pub preserve_thinking: Option<bool>,
    /// `add_vision_id`: prefix image/video placeholders with `Picture N: ` /
    /// `Video N: `.
    pub add_vision_id: bool,
    /// Keep empty assistant turns (reference's `reference_KEEP_EMPTY_TURNS=1`).
    pub keep_empty_turns: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            thinking_mode: None,
            preserve_thinking: None,
            add_vision_id: false,
            keep_empty_turns: keep_empty_turns_env(),
        }
    }
}

fn keep_empty_turns_flag(value: Option<&str>) -> bool {
    value
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn keep_empty_turns_env() -> bool {
    keep_empty_turns_flag(
        ["BITINF_KEEP_EMPTY_TURNS", "reference_KEEP_EMPTY_TURNS"]
            .iter()
            .find_map(|key| std::env::var(key).ok())
            .as_deref(),
    )
}

/// Template keyword arguments produced by request normalization.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TemplateKwargs {
    /// `enable_thinking`: absent unless a request explicitly turned thinking
    /// off.
    pub enable_thinking: Option<bool>,
    /// `reasoning_effort`: absent unless set by the client.
    pub reasoning_effort: Option<String>,
}

impl TemplateKwargs {
    /// Convert to render options with default preservation/empty-turn flags.
    pub fn to_render_options(&self) -> RenderOptions {
        RenderOptions {
            enable_thinking: self.enable_thinking,
            reasoning_effort: self.reasoning_effort.clone(),
            ..RenderOptions::default()
        }
    }
}

/// The result of `openai_to_messages`: template messages, template tools and
/// template kwargs.
#[derive(Debug, Clone, PartialEq)]
pub struct TemplateRequest {
    /// Normalized messages (OpenAI/developer roles already resolved, late
    /// system messages converted to user, tool results ordered by call id).
    pub messages: Vec<Value>,
    /// Normalized tools (a function object per OpenAI tool, or `None` when no
    /// tools were declared).
    pub tools: Option<Vec<Value>>,
    /// Reasoning/thinking template kwargs.
    pub kwargs: TemplateKwargs,
}

/// The unit handle for the built-in ChatML fallback renderer.
///
/// Mirrors the call surface of reference's `ChatTemplate.render` for the default
/// template when no usable Jinja source exists.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChatTemplateFallback;

impl ChatTemplateFallback {
    /// Render template messages. This is the raw template path: a late system
    /// message is an error, exactly like the Jinja template's
    /// `System message must be at the beginning.`.
    pub fn render(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: &RenderOptions,
    ) -> Result<String, TemplateError> {
        render_chat_template(messages, tools, options)
    }

    /// Normalize an OpenAI Chat Completions request and render it with the
    /// default fallback options (`add_generation_prompt` on).
    pub fn render_openai(&self, request: &Value) -> Result<String, TemplateError> {
        let converted = openai_to_template_request(request)?;
        require_messages(&converted.messages)?;
        let options = converted.kwargs.to_render_options();
        render_chat_template(&converted.messages, converted.tools.as_deref(), &options)
    }
}

/// Marker carried through `raise_exception` so a template refusal is
/// distinguishable from a minijinja syntax/type error.
const RAISE_EXCEPTION_MARKER: &str = "\u{1}bitinf-raise-exception\u{1}";

/// A real Jinja chat-template renderer backed by `minijinja`.
///
/// It reproduces the settings reference's Python `ChatTemplate` uses:
/// `trim_blocks=True`, `lstrip_blocks=True`, a `tojson` filter matching
/// Python's `json.dumps(..., ensure_ascii=False)` spacing, the
/// `raise_exception` global, and `namespace()`/`loop.previtem`/
/// `loop.nextitem` (provided by minijinja's default builtins). Use
/// [`ChatTemplate::reference_default`] for the embedded default ChatML template
/// or [`ChatTemplate::from_path`] / [`ChatTemplate::from_source`] for a model's
/// pack template.
///
/// The normalizer keeps the reference's empty-assistant filtering controlled by
/// [`RenderOptions::keep_empty_turns`]. `tool_call` arguments must already be
/// objects (see [`openai_to_template_request`]).
///
/// # Dialect scope
///
/// This renders the template source as written. The default template is fully
/// supported. Model families whose templates need reference's extra Python
/// dialect preparation (Hy4, Inkling, Ling-3.2, Qwen4 effort levels) may parse
/// and render simple cases, but their dialect-specific `template_kwargs` and
/// message rewriting are not ported here. Unsupported Jinja extensions such as
/// `{% generation %}` are a template-load error, not silently ignored.
#[derive(Debug)]
pub struct ChatTemplate {
    source: String,
    env: Environment<'static>,
    dialect: TemplateDialect,
    tool_format: ToolFormat,
}

impl ChatTemplate {
    /// Compile a template from source. This performs the same environment
    /// setup as reference's `ChatTemplate.__init__`, including the no-op
    /// `{% generation %}` extension used by Hugging Face templates.
    pub fn from_source(source: impl Into<String>) -> Result<Self, TemplateError> {
        let source = strip_generation_tags(&source.into());
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.add_filter("tojson", minijinja_tojson);
        env.add_function("raise_exception", minijinja_raise_exception);
        env.set_unknown_method_callback(python_value_method);
        env.add_template_owned("chat_template", source.clone())
            .map_err(|err| TemplateError::Render(format!("cannot compile chat template: {err}")))?;
        let dialect = detect_template_dialect(&source);
        let format = tool_format(&source);
        Ok(Self {
            source,
            env,
            dialect,
            tool_format: format,
        })
    }

    /// Load and compile a `chat_template.jinja` file.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self, TemplateError> {
        let path = path.as_ref();
        let source = fs::read_to_string(path).map_err(|err| {
            TemplateError::Render(format!(
                "cannot read chat template {}: {err}",
                path.display()
            ))
        })?;
        Self::from_source(source)
    }

    /// Compile the embedded reference default template.
    pub fn bitinf_default() -> Result<Self, TemplateError> {
        Self::from_source(BITINF_CHAT_TEMPLATE)
    }

    /// Compile one of the embedded reference family templates.
    pub fn bitinf_family(family: TemplateFamily) -> Result<Self, TemplateError> {
        let source = match family {
            TemplateFamily::Default => BITINF_CHAT_TEMPLATE,
            TemplateFamily::Qwen4 => BITINF_QWEN4_TEMPLATE,
            TemplateFamily::Hy4 => BITINF_HY4_TEMPLATE,
            TemplateFamily::Ling32 => BITINF_LING32_TEMPLATE,
            TemplateFamily::Inkling2 => BITINF_INKLING2_TEMPLATE,
        };
        Self::from_source(source)
    }

    /// The template source this renderer was compiled from.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The detected model-family dialect.
    pub fn dialect(&self) -> TemplateDialect {
        self.dialect
    }

    /// The tool-call spelling documented by this template.
    pub fn tool_format(&self) -> ToolFormat {
        self.tool_format
    }

    /// Render messages with the model's Jinja template.
    ///
    /// Completed empty assistant turns are dropped exactly like reference's
    /// `ChatTemplate.render`, unless [`RenderOptions::keep_empty_turns`] is set.
    /// Options that correspond to absent Jinja variables (`enable_thinking`,
    /// `preserve_thinking`, `reasoning_effort`) are omitted from the context,
    /// preserving the template's `is defined` / `|default` behavior.
    pub fn render(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: &RenderOptions,
    ) -> Result<String, TemplateError> {
        let last_index = messages.len().saturating_sub(1);
        let mut filtered: Vec<Value> = messages
            .iter()
            .enumerate()
            .filter(|(index, message)| {
                options.keep_empty_turns
                    || std::env::var(crate::compat::ENV_KEEP_EMPTY_TURNS).as_deref() == Ok("1")
                    || *index == last_index
                    || !is_skippable_empty_assistant(message)
            })
            .map(|(_, message)| message.clone())
            .collect();
        let options = family_render_options(self.dialect, options)?;
        if self.dialect == TemplateDialect::Inkling2 {
            filtered = prepare_inkling_messages(&filtered);
            let has_tools = tools.is_some_and(|tools| !tools.is_empty());
            let thinking = options.enable_thinking == Some(true);
            filtered = crate::inkling_dialect::prepare_messages(&filtered, has_tools, thinking);
        }
        let mut context = Map::new();
        context.insert("messages".to_string(), Value::Array(filtered));
        context.insert(
            "tools".to_string(),
            match tools {
                Some(tools) => Value::Array(tools.to_vec()),
                None => Value::Null,
            },
        );
        context.insert(
            "add_generation_prompt".to_string(),
            Value::Bool(options.add_generation_prompt),
        );
        context.insert(
            "add_vision_id".to_string(),
            Value::Bool(options.add_vision_id),
        );
        if let Some(enable_thinking) = options.enable_thinking {
            context.insert("enable_thinking".to_string(), Value::Bool(enable_thinking));
        }
        if let Some(reasoning_effort) = &options.reasoning_effort {
            context.insert(
                "reasoning_effort".to_string(),
                Value::String(reasoning_effort.clone()),
            );
        }
        if let Some(preserve_thinking) = options.preserve_thinking {
            context.insert(
                "preserve_thinking".to_string(),
                Value::Bool(preserve_thinking),
            );
            if self.dialect == TemplateDialect::Hy4 {
                context.insert(
                    "preserved_thinking".to_string(),
                    Value::Bool(preserve_thinking),
                );
            }
        }
        let template = self
            .env
            .get_template("chat_template")
            .map_err(map_minijinja_error)?;
        template
            .render(Value::Object(context))
            .map_err(map_minijinja_error)
    }

    /// Normalize an OpenAI Chat Completions request using this template's
    /// dialect-specific media support.
    pub fn template_request(&self, request: &Value) -> Result<TemplateRequest, TemplateError> {
        openai_to_template_request_for_dialect(request, self.dialect)
    }

    /// Normalize an OpenAI Chat Completions request and render it with the
    /// model's Jinja template and default template options.
    pub fn render_openai(&self, request: &Value) -> Result<String, TemplateError> {
        let converted = self.template_request(request)?;
        require_messages(&converted.messages)?;
        let options = self.options_for_request(request, &converted.kwargs);
        self.render_for_generation(&converted.messages, converted.tools.as_deref(), &options)
    }

    /// Render a generation prompt, including the family's final opener.
    /// Inkling-2-Mini gets [`finish_inkling_prompt`] applied when thinking is
    /// off; other families return the plain rendered template.
    pub fn render_for_generation(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: &RenderOptions,
    ) -> Result<String, TemplateError> {
        let adjusted = family_render_options(self.dialect, options)?;
        let prompt = self.render(messages, tools, options)?;
        if self.dialect == TemplateDialect::Inkling2 {
            let thinking = adjusted.enable_thinking == Some(true);
            let has_tools = tools.is_some_and(|tools| !tools.is_empty());
            return Ok(finish_inkling_prompt(&prompt, has_tools, thinking));
        }
        Ok(prompt)
    }

    fn options_for_request(&self, request: &Value, kwargs: &TemplateKwargs) -> RenderOptions {
        let mut options = kwargs.to_render_options();
        if matches!(
            self.dialect,
            TemplateDialect::Qwen4
                | TemplateDialect::Hy4
                | TemplateDialect::Ling32
                | TemplateDialect::Inkling2
        ) && options.enable_thinking != Some(false)
        {
            if let Some(raw) = raw_request_effort(request) {
                options.reasoning_effort = Some(raw);
            }
        }
        if self.dialect == TemplateDialect::Ling32 {
            if let Some(enabled) = request
                .get("chat_template_kwargs")
                .and_then(Value::as_object)
                .and_then(|ctk| ctk.get("enable_thinking"))
                .and_then(Value::as_bool)
            {
                options.enable_thinking = Some(enabled);
                options.reasoning_effort = None;
            }
        }
        options
    }
}

/// A local serve bundle: tokenizer pack + chat template + control-token
/// literal marks. This is the Rust-side equivalent of the objects reference
/// serve builds from `<tokenizer_dir>` (falling back to the embedded default
/// template when no `chat_template.jinja` exists).
pub struct LocalServeAssets {
    pub tokenizer: Arc<Tokenizer>,
    pub template: ChatTemplate,
    pub control_tokens: Vec<String>,
    pub literal_tags: Vec<(String, String)>,
    /// False when the embedded default template is used because the pack had
    /// no `chat_template.jinja`.
    pub uses_model_template: bool,
    /// Incremental prompt cache (kept across local serve requests).
    pub prompt_encoder: PromptEncoder,
}

impl LocalServeAssets {
    /// Load `<tokenizer_dir>` (`vocab.json`, `merges.txt`, `token_type.json`,
    /// optional `tokenizer.json` and `chat_template.jinja`).
    pub fn load<P: AsRef<Path>>(tokenizer_dir: P) -> Result<Self, TemplateError> {
        let tokenizer_dir = tokenizer_dir.as_ref();
        let pack = Tokenizer::load_pack(tokenizer_dir)
            .map_err(|err| TemplateError::Render(format!("cannot load tokenizer pack: {err}")))?;
        let pack_template = pack
            .chat_template
            .as_deref()
            .filter(|source| !source.trim().is_empty())
            .map(str::to_string);
        let config_template = if pack_template.is_none() {
            fs::read_to_string(tokenizer_dir.join("tokenizer_config.json"))
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .and_then(|config| {
                    config
                        .get("chat_template")
                        .and_then(Value::as_str)
                        .filter(|source| !source.trim().is_empty())
                        .map(str::to_string)
                })
        } else {
            None
        };
        let model_template = pack_template.or(config_template);
        let uses_model_template = model_template.is_some();
        let template = match model_template {
            Some(source) => ChatTemplate::from_source(source)?,
            None => ChatTemplate::bitinf_default()?,
        };
        let tokenizer = Arc::new(pack.tokenizer);
        let control_tokens = tokenizer.control_tokens();
        let tags = literal_tags(&control_tokens);
        let prompt_encoder = PromptEncoder::new(Arc::clone(&tokenizer), 4);
        Ok(Self {
            tokenizer,
            template,
            control_tokens,
            literal_tags: tags,
            uses_model_template,
            prompt_encoder,
        })
    }

    /// Render an OpenAI request without encoding.
    pub fn render_openai(&self, request: &Value) -> Result<String, TemplateError> {
        self.template.render_openai(request)
    }

    /// Render and tokenize an OpenAI request with literal-tag marking and
    /// plain-span encoding, mirroring reference serve's `encode_prompt`.
    pub fn render_and_encode(&self, request: &Value) -> Result<(String, Vec<u32>), TemplateError> {
        self.render_and_encode_with(request, None)
    }

    /// Same as [`LocalServeAssets::render_and_encode`], optionally overriding
    /// the request-derived render options (local serve uses this to keep the
    /// embedded default template's reasoning preamble off when the pack has
    /// no model template).
    pub fn render_and_encode_with(
        &self,
        request: &Value,
        options_override: Option<&RenderOptions>,
    ) -> Result<(String, Vec<u32>), TemplateError> {
        let converted = self.template.template_request(request)?;
        require_messages(&converted.messages)?;
        let options = match options_override {
            Some(options) => options.clone(),
            None => self
                .template
                .options_for_request(request, &converted.kwargs),
        };
        let marked = mark_think_literals(
            &converted.messages,
            converted.tools.as_deref(),
            &self.literal_tags,
        );
        let mut prompt = self.template.render_for_generation(
            &marked.messages,
            marked.tools.as_deref(),
            &options,
        )?;
        let mut plain = Vec::new();
        if marked.changed {
            let (restored, spans) = unmark_think_literals(&prompt, &self.literal_tags);
            prompt = restored;
            plain = spans;
        }
        let ids = self
            .prompt_encoder
            .encode(&prompt, &plain, true)
            .map_err(|err| TemplateError::Render(format!("cannot encode prompt: {err}")))?;
        Ok((prompt, ids))
    }

    /// Render and tokenize an OpenAI request, returning only ids.
    pub fn encode_prompt(&self, request: &Value) -> Result<Vec<u32>, TemplateError> {
        self.render_and_encode(request).map(|(_, ids)| ids)
    }
}

fn raw_request_effort(request: &Value) -> Option<String> {
    let object = request.as_object()?;
    if object
        .get("reasoning_effort")
        .is_some_and(|value| !value.is_null() && value.as_str() != Some(""))
    {
        return object
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .map(str::to_string);
    }
    if let Some(effort) = object
        .get("reasoning")
        .and_then(Value::as_object)
        .and_then(|reasoning| reasoning.get("effort"))
        .and_then(Value::as_str)
    {
        return Some(effort.to_string());
    }
    let ctk = object
        .get("chat_template_kwargs")
        .and_then(Value::as_object)?;
    if ctk.get("enable_thinking") == Some(&Value::Bool(false)) {
        return None;
    }
    ctk.get("reasoning_effort")
        .or_else(|| ctk.get("thinking_mode"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn hy4_normalize_effort(value: &str) -> &'static str {
    match value.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "no_think" | "disabled" | "false" => "no_think",
        "xhigh" | "max" | "maximum" => "max",
        _ => "high",
    }
}

fn inkling_normalize_effort(value: Option<&str>) -> Result<&'static str, TemplateError> {
    let env_default = || {
        let raw = std::env::var(crate::compat::ENV_INKLING_EFFORT).unwrap_or_default();
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => "none",
            "minimal" => "minimal",
            "low" => "low",
            "medium" => "medium",
            "high" => "high",
            "xhigh" => "xhigh",
            "max" => "max",
            _ => "low",
        }
    };
    let Some(value) = value else {
        return Ok(env_default());
    };
    let key = value.trim().to_ascii_lowercase();
    if key.is_empty() {
        return Ok(env_default());
    }
    match key.as_str() {
        "none" | "off" | "no_think" | "disabled" | "false" | "0" | "0.0" => Ok("none"),
        "minimal" | "min" => Ok("minimal"),
        "low" => Ok("low"),
        "medium" | "med" => Ok("medium"),
        "high" | "auto" | "default" => Ok("high"),
        "xhigh" => Ok("xhigh"),
        "max" | "maximum" => Ok("max"),
        number => {
            let parsed: f64 = number.parse().map_err(|_| {
                TemplateError::render(format!(
                    "unknown reasoning effort {value:?}: use none, minimal, low, medium, high or max (or a number from 0 to 0.99)"
                ))
            })?;
            if parsed <= 0.0 {
                Ok("none")
            } else if parsed > 0.99 {
                Ok("max")
            } else if parsed <= 0.1 {
                Ok("minimal")
            } else if parsed < 0.5 {
                Ok("low")
            } else if parsed < 0.9 {
                Ok("medium")
            } else if parsed < 0.99 {
                Ok("high")
            } else {
                Ok("xhigh")
            }
        }
    }
}

fn ling32_off_word(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "none" | "off" | "no_think" | "disabled" | "false" | "0" | "no" | "minimal"
    )
}

fn family_render_options(
    dialect: TemplateDialect,
    options: &RenderOptions,
) -> Result<RenderOptions, TemplateError> {
    let mut adjusted = options.clone();
    match dialect {
        TemplateDialect::Qwen4 => {
            if let Some(effort) = options.reasoning_effort.as_deref() {
                let key = effort.trim().to_ascii_lowercase();
                let level = match key.as_str() {
                    "none" | "off" | "minimal" | "disabled" | "false" => None,
                    "low" => Some("low"),
                    "medium" | "high" => Some("high"),
                    "xhigh" | "max" | "maximum" => Some("xhigh"),
                    _ => Some("high"),
                };
                match level {
                    Some(level) => adjusted.reasoning_effort = Some(level.to_string()),
                    None => {
                        adjusted.reasoning_effort = None;
                        adjusted.enable_thinking = Some(false);
                    }
                }
            }
            if adjusted.enable_thinking == Some(false) {
                adjusted.reasoning_effort = None;
            }
        }
        TemplateDialect::Hy4 => {
            if adjusted.thinking_mode.is_some()
                && adjusted
                    .reasoning_effort
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .is_empty()
            {
                adjusted.reasoning_effort = adjusted.thinking_mode.clone();
            }
            if adjusted.enable_thinking == Some(false) {
                adjusted.reasoning_effort = Some("no_think".to_string());
            } else if let Some(effort) = adjusted.reasoning_effort.as_deref() {
                if !effort.trim().is_empty() {
                    adjusted.reasoning_effort = Some(hy4_normalize_effort(effort).to_string());
                }
            }
            if adjusted.reasoning_effort.as_deref() == Some("no_think") {
                adjusted.enable_thinking = Some(false);
            }
            adjusted.thinking_mode = None;
        }
        TemplateDialect::Ling32 => {
            let enabled = match adjusted.enable_thinking {
                Some(value) => value,
                None => match adjusted
                    .reasoning_effort
                    .as_deref()
                    .or(adjusted.thinking_mode.as_deref())
                {
                    Some(value) if !value.trim().is_empty() => !ling32_off_word(value),
                    _ => std::env::var(crate::compat::ENV_LING32_THINKING).is_ok_and(|value| {
                        matches!(
                            value.trim().to_ascii_lowercase().as_str(),
                            "on" | "true" | "1" | "yes" | "high"
                        )
                    }),
                },
            };
            adjusted.enable_thinking = Some(enabled);
            adjusted.reasoning_effort = None;
            adjusted.thinking_mode = None;
        }
        TemplateDialect::Inkling2 => {
            let word = if adjusted.enable_thinking == Some(false) {
                "none"
            } else {
                inkling_normalize_effort(adjusted.reasoning_effort.as_deref())?
            };
            adjusted.reasoning_effort = Some(word.to_string());
            adjusted.enable_thinking = Some(word != "none");
            adjusted.thinking_mode = None;
        }
        TemplateDialect::Default | TemplateDialect::Other => {}
    }
    Ok(adjusted)
}

fn prepare_inkling_messages(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|message| {
            let Some(object) = message.as_object() else {
                return message.clone();
            };
            let Some(calls) = object.get("tool_calls").and_then(Value::as_array) else {
                return message.clone();
            };
            let mut changed = false;
            let new_calls: Vec<Value> = calls
                .iter()
                .map(|call| {
                    let Some(call_object) = call.as_object() else {
                        return call.clone();
                    };
                    let Some(function) = call_object.get("function").and_then(Value::as_object)
                    else {
                        return call.clone();
                    };
                    let Some(arguments) = function.get("arguments") else {
                        return call.clone();
                    };
                    let replacement = match arguments {
                        Value::String(text) => match serde_json::from_str::<Value>(text) {
                            Ok(Value::Object(_)) => Some(serde_json::from_str(text).unwrap()),
                            Ok(other) => Some(json!({"value": other})),
                            Err(_) => Some(json!({"raw": text})),
                        },
                        Value::Null => Some(Value::Object(Map::new())),
                        _ => None,
                    };
                    let Some(replacement) = replacement else {
                        return call.clone();
                    };
                    changed = true;
                    let mut new_function = function.clone();
                    new_function.insert("arguments".to_string(), replacement);
                    let mut new_call = call_object.clone();
                    new_call.insert("function".to_string(), Value::Object(new_function));
                    Value::Object(new_call)
                })
                .collect();
            if changed {
                let mut new_message = object.clone();
                new_message.insert("tool_calls".to_string(), Value::Array(new_calls));
                Value::Object(new_message)
            } else {
                message.clone()
            }
        })
        .collect()
}

/// The structured response-format requested by an OpenAI request.
#[derive(Debug, Clone, PartialEq)]
pub enum StructuredFormatKind {
    /// `response_format.type == "json_object"`.
    JsonObject,
    /// `response_format.type == "json_schema"` with its declared name.
    JsonSchema { name: String, strict: Option<bool> },
}

/// A validated (shape-checked) structured output request and its JSON Schema.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuredFormat {
    pub kind: StructuredFormatKind,
    pub schema: Value,
    pub repair_latex_escapes: bool,
}

/// Port of reference `structured.repair_latex_escapes`: double backslashes that
/// do not start a valid JSON escape so LaTeX-like text still parses.
pub fn repair_latex_escapes(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if ch != '\\' {
            out.push(ch);
            index += 1;
            continue;
        }
        let next = chars.get(index + 1).copied();
        if matches!(next, Some('\\' | '"' | '/' | 'b' | 'f' | 'n' | 'r' | 't')) {
            out.push(ch);
            if let Some(next) = next {
                out.push(next);
            }
            index += 2;
        } else if next == Some('u')
            && index + 6 <= chars.len()
            && chars[index + 2..index + 6]
                .iter()
                .all(|ch| ch.is_ascii_hexdigit())
        {
            for ch in &chars[index..index + 6] {
                out.push(*ch);
            }
            index += 6;
        } else {
            out.push('\\');
            out.push('\\');
            index += 1;
        }
    }
    out
}

/// Port of reference `structured.extract_json`: prefer a fenced block, then the
/// first balanced JSON object (or a bracketed run that starts before it).
pub fn extract_json(text: &str) -> String {
    let mut s = text.trim().to_string();
    if s.is_empty() {
        return s;
    }
    if s.starts_with("```") {
        if let Some(first) = s.find('\n') {
            let after = &s[first + 1..];
            if let Some(end) = after.find("```") {
                s = after[..end].trim().to_string();
            }
        }
    }
    let Some(start) = s.find('{') else {
        return s;
    };
    // An array may wrap the first object (reference returns from that bracket).
    if let Some(bracket) = s[..start].find('[') {
        let between: String = s[bracket + 1..start]
            .chars()
            .filter(|ch| *ch != '[')
            .collect();
        if between.trim().is_empty() {
            return s[bracket..].to_string();
        }
    }
    let bytes = s.as_bytes();
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escaped = false;
    for (index, byte) in bytes.iter().enumerate().skip(start) {
        let ch = *byte as char;
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else {
            match ch {
                '"' => in_string = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return s[start..=index].to_string();
                    }
                }
                _ => {}
            }
        }
    }
    s[start..].to_string()
}

fn schema_only_objects(node: &Value, root: &Value, refs: &mut Vec<String>) -> bool {
    let Some(object) = node.as_object() else {
        return false;
    };
    if object.get("type").and_then(Value::as_str) == Some("object") {
        return true;
    }
    if let Some(reference) = object.get("$ref").and_then(Value::as_str) {
        if reference.starts_with('#') && !refs.iter().any(|seen| seen == reference) {
            refs.push(reference.to_string());
            let mut target = root;
            let mut valid = true;
            for part in reference[1..].split('/').skip(1) {
                let part = part.replace("~1", "/").replace("~0", "~");
                match target.get(&part) {
                    Some(next) => target = next,
                    None => {
                        valid = false;
                        break;
                    }
                }
            }
            let result = valid && schema_only_objects(target, root, refs);
            refs.pop();
            return result;
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = object.get(key).and_then(Value::as_array) {
            if !branches.is_empty()
                && branches
                    .iter()
                    .all(|branch| schema_only_objects(branch, root, refs))
            {
                return true;
            }
        }
    }
    object
        .get("allOf")
        .and_then(Value::as_array)
        .is_some_and(|branches| {
            branches
                .iter()
                .any(|branch| schema_only_objects(branch, root, refs))
        })
}

fn check_local_refs(node: &Value) -> Result<(), TemplateError> {
    match node {
        Value::Object(object) => {
            for key in ["$ref", "$dynamicRef"] {
                if let Some(reference) = object.get(key).and_then(Value::as_str) {
                    if !reference.starts_with('#') {
                        return Err(TemplateError::invalid(
                            "response_format supports only local schema references (#...)",
                        ));
                    }
                }
            }
            for value in object.values() {
                check_local_refs(value)?;
            }
        }
        Value::Array(items) => {
            for value in items {
                check_local_refs(value)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Port of reference `structured.prepare_format`: validate `response_format`,
/// inject the output-format directive into the messages, and return the
/// validator description. `json_schema` supports the object-root checks and
/// the schema subset implemented by [`StructuredFormat::validate`].
pub fn prepare_format(
    response_format: Option<&Value>,
    messages: &[Value],
    with_tools: bool,
) -> Result<(Vec<Value>, Option<StructuredFormat>), TemplateError> {
    let Some(response_format) = response_format else {
        return Ok((messages.to_vec(), None));
    };
    if !response_format.is_object() {
        return Err(TemplateError::invalid("response_format must be an object"));
    }
    let kind = response_format
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("");
    let (schema, kind) = match kind {
        "text" => return Ok((messages.to_vec(), None)),
        "json_object" => (json!({"type": "object"}), StructuredFormatKind::JsonObject),
        "json_schema" => {
            let spec = response_format
                .get("json_schema")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    TemplateError::invalid("response_format.json_schema needs a schema object")
                })?;
            let schema = spec
                .get("schema")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    TemplateError::invalid("response_format.json_schema needs a schema object")
                })?;
            let name = spec
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| TemplateError::invalid("response_format.json_schema needs a name"))?
                .to_string();
            let strict = match spec.get("strict") {
                None => None,
                Some(Value::Bool(strict)) => Some(*strict),
                Some(_) => {
                    return Err(TemplateError::invalid(
                        "response_format.json_schema.strict must be boolean",
                    ))
                }
            };
            let schema_value = Value::Object(schema.clone());
            let mut refs = Vec::new();
            if !schema_only_objects(&schema_value, &schema_value, &mut refs) {
                return Err(TemplateError::invalid(
                    "response_format schema must accept only JSON objects at its root (type object, or anyOf/oneOf of object schemas)",
                ));
            }
            check_local_refs(&schema_value)?;
            (
                schema_value,
                StructuredFormatKind::JsonSchema { name, strict },
            )
        }
        _ => {
            return Err(TemplateError::invalid(
                "response_format.type must be text, json_object or json_schema",
            ))
        }
    };
    let mut directive = "OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. No Markdown, headings, code fences, commentary, or text outside the JSON. Use every required field, correct types, and only allowed fields. Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n".to_string();
    directive.push_str(&json_dumps_with(&schema, false, ",", ":"));
    if with_tools {
        directive.push_str("\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is what you write once you are done with the tools.");
    }
    let repair_latex_escapes = response_format
        .get("repair_latex_escapes")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let format = StructuredFormat {
        kind,
        schema,
        repair_latex_escapes,
    };
    let mut result = messages.to_vec();
    if let Some(Value::Object(first)) = result.first_mut() {
        if first.get("role").and_then(Value::as_str) == Some("system") {
            match first.get_mut("content") {
                Some(Value::Array(parts)) => {
                    parts.push(json!({"type": "text", "text": directive}));
                }
                Some(Value::String(content)) => {
                    content.push_str("\n\n");
                    content.push_str(&directive);
                }
                _ => {
                    first.insert(
                        "content".to_string(),
                        Value::String(format!("\n\n{directive}")),
                    );
                }
            }
            return Ok((result, Some(format)));
        }
    }
    result.insert(0, json!({"role": "system", "content": directive}));
    Ok((result, Some(format)))
}

fn json_type_matches(value: &Value, schema_type: &str) -> bool {
    match schema_type {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => {
            value.as_i64().is_some()
                || value.as_u64().is_some()
                || value.as_f64().is_some_and(|number| number.fract() == 0.0)
        }
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        _ => false,
    }
}

fn resolve_local_schema<'a>(schema: &'a Value, root: &'a Value) -> Option<&'a Value> {
    let reference = schema.get("$ref").and_then(Value::as_str)?;
    if !reference.starts_with('#') {
        return None;
    }
    let mut target = root;
    for part in reference[1..].split('/').skip(1) {
        let part = part.replace("~1", "/").replace("~0", "~");
        target = target.get(&part)?;
    }
    Some(target)
}

pub(crate) fn validate_json_format(format: &str, text: &str) -> Result<(), String> {
    let invalid = || format!("string does not match format {format:?}");
    match format {
        "date" => chrono::NaiveDate::parse_from_str(text, "%Y-%m-%d")
            .map(|_| ())
            .map_err(|_| invalid()),
        "time" => {
            let simple = chrono::NaiveTime::parse_from_str(text, "%H:%M:%S").is_ok()
                || chrono::NaiveTime::parse_from_str(text, "%H:%M:%S%.f").is_ok();
            if simple || chrono::DateTime::parse_from_rfc3339(&format!("1970-01-01T{text}")).is_ok()
            {
                Ok(())
            } else {
                Err(invalid())
            }
        }
        "date-time" => chrono::DateTime::parse_from_rfc3339(text)
            .map(|_| ())
            .map_err(|_| invalid()),
        "email" => {
            let mut parts = text.split('@');
            let local = parts.next().unwrap_or("");
            let domain = parts.next().unwrap_or("");
            if parts.next().is_none()
                && !local.is_empty()
                && !domain.is_empty()
                && !text.chars().any(char::is_whitespace)
                && !domain.starts_with('.')
                && !domain.ends_with('.')
                && !domain.contains("..")
            {
                Ok(())
            } else {
                Err(invalid())
            }
        }
        "uri" => {
            let valid_scheme = text.split_once(':').is_some_and(|(scheme, rest)| {
                !scheme.is_empty()
                    && scheme
                        .chars()
                        .next()
                        .is_some_and(|ch| ch.is_ascii_alphabetic())
                    && scheme
                        .chars()
                        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.'))
                    && !rest.chars().any(char::is_whitespace)
            });
            if valid_scheme {
                Ok(())
            } else {
                Err(invalid())
            }
        }
        "uri-reference" => {
            if text.chars().any(char::is_whitespace) {
                Err(invalid())
            } else {
                Ok(())
            }
        }
        "uuid" => uuid::Uuid::parse_str(text)
            .map(|_| ())
            .map_err(|_| invalid()),
        "ipv4" => text
            .parse::<std::net::Ipv4Addr>()
            .map(|_| ())
            .map_err(|_| invalid()),
        "ipv6" => text
            .parse::<std::net::Ipv6Addr>()
            .map(|_| ())
            .map_err(|_| invalid()),
        "hostname" => {
            let valid = !text.is_empty()
                && text.len() <= 253
                && text.split('.').all(|label| {
                    !label.is_empty()
                        && label.len() <= 63
                        && !label.starts_with('-')
                        && !label.ends_with('-')
                        && label
                            .chars()
                            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-')
                });
            if valid {
                Ok(())
            } else {
                Err(invalid())
            }
        }
        _ => Ok(()),
    }
}

fn validate_schema(
    value: &Value,
    schema: &Value,
    root: &Value,
    path: &str,
) -> Result<(), TemplateError> {
    if let Some(target) = resolve_local_schema(schema, root) {
        return validate_schema(value, target, root, path);
    }
    if let Some(schema_type) = schema.get("type") {
        let matches = match schema_type {
            Value::String(kind) => json_type_matches(value, kind),
            Value::Array(kinds) => kinds
                .iter()
                .filter_map(Value::as_str)
                .any(|kind| json_type_matches(value, kind)),
            _ => true,
        };
        if !matches {
            return Err(TemplateError::Structured(format!(
                "model output failed the JSON Schema at {path}: value is not of type {schema_type}"
            )));
        }
    }
    if let Some(constant) = schema.get("const") {
        if value != constant {
            return Err(TemplateError::Structured(format!(
                "model output failed the JSON Schema at {path}: value does not match const"
            )));
        }
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        if !values.iter().any(|allowed| allowed == value) {
            return Err(TemplateError::Structured(format!(
                "model output failed the JSON Schema at {path}: value is not one of the allowed values"
            )));
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = schema.get(key).and_then(Value::as_array) {
            let mut matches = 0;
            for branch in branches {
                if validate_schema(value, branch, root, path).is_ok() {
                    matches += 1;
                }
            }
            if (key == "anyOf" && matches == 0) || (key == "oneOf" && matches != 1) {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: value failed {key}"
                )));
            }
        }
    }
    if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            validate_schema(value, branch, root, path)?;
        }
    }
    if let Some(not_schema) = schema.get("not") {
        if validate_schema(value, not_schema, root, path).is_ok() {
            return Err(TemplateError::Structured(format!(
                "model output failed the JSON Schema at {path}: value matched a forbidden schema"
            )));
        }
    }
    if let Some(if_schema) = schema.get("if") {
        let branch = if validate_schema(value, if_schema, root, path).is_ok() {
            schema.get("then")
        } else {
            schema.get("else")
        };
        if let Some(branch) = branch {
            validate_schema(value, branch, root, path)?;
        }
    }
    if let Some(object) = value.as_object() {
        if let Some(minimum) = schema.get("minProperties").and_then(Value::as_u64) {
            if object.len() < minimum as usize {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: object has fewer than {minimum} properties"
                )));
            }
        }
        if let Some(maximum) = schema.get("maxProperties").and_then(Value::as_u64) {
            if object.len() > maximum as usize {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: object has more than {maximum} properties"
                )));
            }
        }
        if let Some(required) = schema.get("required").and_then(Value::as_array) {
            for key in required.iter().filter_map(Value::as_str) {
                if !object.contains_key(key) {
                    return Err(TemplateError::Structured(format!(
                        "model output failed the JSON Schema at {path}: missing required property {key:?}"
                    )));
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
                validate_schema(child, property_schema, root, &child_path)?;
            } else if let Some(additional) = schema.get("additionalProperties") {
                match additional {
                    Value::Bool(false) => {
                        return Err(TemplateError::Structured(format!(
                            "model output failed the JSON Schema at {child_path}: additional property {key:?} is not allowed"
                        )));
                    }
                    Value::Object(_) => validate_schema(child, additional, root, &child_path)?,
                    _ => {}
                }
            }
        }
        let count = object.len() as u64;
        if let Some(minimum) = schema.get("minProperties").and_then(Value::as_u64) {
            if count < minimum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: object has fewer than {minimum} properties"
                )));
            }
        }
        if let Some(maximum) = schema.get("maxProperties").and_then(Value::as_u64) {
            if count > maximum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: object has more than {maximum} properties"
                )));
            }
        }
        if let Some(property_names) = schema.get("propertyNames") {
            for key in object.keys() {
                let child_path = if path == "/" {
                    format!("/{key}")
                } else {
                    format!("{path}/{key}")
                };
                validate_schema(
                    &Value::String(key.clone()),
                    property_names,
                    root,
                    &child_path,
                )?;
            }
        }
        for (keyword, schema_keyword) in [("dependentRequired", true), ("dependentSchemas", false)]
        {
            if let Some(dependencies) = schema.get(keyword).and_then(Value::as_object) {
                for (trigger, dependency) in dependencies {
                    if !object.contains_key(trigger) {
                        continue;
                    }
                    if schema_keyword {
                        if let Some(required) = dependency.as_array() {
                            for key in required.iter().filter_map(Value::as_str) {
                                if !object.contains_key(key) {
                                    return Err(TemplateError::Structured(format!(
                                        "model output failed the JSON Schema at {path}: property {trigger:?} requires {key:?}"
                                    )));
                                }
                            }
                        }
                    } else {
                        validate_schema(value, dependency, root, path)?;
                    }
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
                                return Err(TemplateError::Structured(format!(
                                    "model output failed the JSON Schema at {path}: property {trigger:?} requires {key:?}"
                                )));
                            }
                        }
                    }
                    Value::Object(_) => validate_schema(value, dependency, root, path)?,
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
                        validate_schema(item, item_schema, root, &item_path)?;
                    } else if let Some(additional) = schema.get("additionalItems") {
                        match additional {
                            Value::Bool(false) => {
                                return Err(TemplateError::Structured(format!(
                                    "model output failed the JSON Schema at {item_path}: additional array item is not allowed"
                                )));
                            }
                            Value::Object(_) => {
                                validate_schema(item, additional, root, &item_path)?
                            }
                            _ => {}
                        }
                    }
                }
            }
            Some(items_schema) => {
                for (index, item) in items.iter().enumerate() {
                    validate_schema(item, items_schema, root, &format!("{path}/{index}"))?;
                }
            }
            None => {}
        }
        let count = items.len() as u64;
        if let Some(minimum) = schema.get("minItems").and_then(Value::as_u64) {
            if count < minimum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: array has fewer than {minimum} items"
                )));
            }
        }
        if let Some(maximum) = schema.get("maxItems").and_then(Value::as_u64) {
            if count > maximum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: array has more than {maximum} items"
                )));
            }
        }
        if schema.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
            for (index, item) in items.iter().enumerate() {
                if items[..index].iter().any(|previous| previous == item) {
                    return Err(TemplateError::Structured(format!(
                        "model output failed the JSON Schema at {path}: array items are not unique"
                    )));
                }
            }
        }
    }
    if let Some(text) = value.as_str() {
        let length = text.chars().count() as u64;
        if let Some(minimum) = schema.get("minLength").and_then(Value::as_u64) {
            if length < minimum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: string is shorter than {minimum}"
                )));
            }
        }
        if let Some(maximum) = schema.get("maxLength").and_then(Value::as_u64) {
            if length > maximum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: string is longer than {maximum}"
                )));
            }
        }
        if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
            match regex_is_match(pattern, text) {
                Some(true) => {}
                Some(false) => {
                    return Err(TemplateError::Structured(format!(
                        "model output failed the JSON Schema at {path}: string does not match pattern {pattern:?}"
                    )));
                }
                None => {
                    return Err(TemplateError::Structured(format!(
                        "model output could not be validated at {path}: pattern {pattern:?} is not supported by the regex engine"
                    )));
                }
            }
        }
        if let Some(format) = schema.get("format").and_then(Value::as_str) {
            if let Err(message) = validate_json_format(format, text) {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: {message}"
                )));
            }
        }
    }
    if let Some(number) = value.as_f64() {
        if let Some(minimum) = schema.get("minimum").and_then(Value::as_f64) {
            if number < minimum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: number is below minimum {minimum}"
                )));
            }
        }
        if let Some(maximum) = schema.get("maximum").and_then(Value::as_f64) {
            if number > maximum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: number is above maximum {maximum}"
                )));
            }
        }
        if let Some(minimum) = schema.get("exclusiveMinimum").and_then(Value::as_f64) {
            if number <= minimum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: number is not above {minimum}"
                )));
            }
        }
        if let Some(maximum) = schema.get("exclusiveMaximum").and_then(Value::as_f64) {
            if number >= maximum {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: number is not below {maximum}"
                )));
            }
        }
        if let Some(divisor) = schema.get("multipleOf").and_then(Value::as_f64) {
            if divisor > 0.0 && (number / divisor - (number / divisor).round()).abs() > 1e-9 {
                return Err(TemplateError::Structured(format!(
                    "model output failed the JSON Schema at {path}: number is not a multiple of {divisor}"
                )));
            }
        }
    }
    Ok(())
}

impl StructuredFormat {
    /// Parse the model's answer using [`extract_json`], optionally repair
    /// invalid backslash escapes, require one JSON object, and validate the
    /// supported JSON Schema subset.
    pub fn validate(&self, text: &str) -> Result<Value, TemplateError> {
        let extracted = extract_json(text);
        let parsed = match serde_json::from_str::<Value>(&extracted) {
            Ok(value) => value,
            Err(error) if self.repair_latex_escapes => serde_json::from_str::<Value>(
                &repair_latex_escapes(&extract_json(text)),
            )
            .map_err(|_| {
                TemplateError::Structured(format!("model did not return valid JSON: {error}"))
            })?,
            Err(error) => {
                return Err(TemplateError::Structured(format!(
                    "model did not return valid JSON: {error}"
                )));
            }
        };
        if !parsed.is_object() {
            return Err(TemplateError::Structured(
                "model output failed the JSON Schema at /: the answer is not a JSON object"
                    .to_string(),
            ));
        }
        if matches!(self.kind, StructuredFormatKind::JsonSchema { .. }) {
            validate_schema(&parsed, &self.schema, &self.schema, "/")?;
        }
        Ok(parsed)
    }

    /// Validate and return the same compact canonical JSON form reference's
    /// `validated_json` returns.
    pub fn validated_json(&self, text: &str) -> Result<String, TemplateError> {
        self.validate(text)
            .map(|value| json_dumps_with(&value, false, ",", ":"))
    }
}

/// Port of reference `inkling_dialect.finish_prompt`: when Inkling-2-Mini is not
/// thinking, append the explicit channel opener the model expects after the
/// template's `<|end_message|>`. Idempotent and safe to call after render.
pub fn finish_inkling_prompt(prompt: &str, has_tools: bool, thinking: bool) -> String {
    let prompt = prompt.replace(crate::compat::EMPTY_THINK_MARKER, "");
    if prompt.is_empty() || thinking {
        return prompt;
    }
    let empty_think = "<|message_model|><|content_thinking|><|end_message|>";
    if prompt.ends_with("<|content_text|>")
        || prompt.ends_with("<|content_invoke_tool_json|>")
        || prompt.ends_with("<|content_invoke_tool_text|>")
        || prompt.ends_with(empty_think)
    {
        return prompt;
    }
    if prompt.ends_with("<|message_model|>") {
        return prompt.to_string()
            + if has_tools {
                "<|content_thinking|><|end_message|>"
            } else {
                "<|content_text|>"
            };
    }
    prompt.to_string()
        + if has_tools {
            empty_think
        } else {
            "<|message_model|><|content_text|>"
        }
}

/// `tojson` filter matching Python's `json.dumps` options the family
/// templates use: `ensure_ascii`, `sort_keys`, and `separators`. Object key
/// order follows serde_json's sorted map regardless of `sort_keys`.
fn minijinja_tojson(
    value: &JinjaValue,
    positional_indent: Option<JinjaValue>,
    args: Kwargs,
) -> Result<String, minijinja::Error> {
    let json = serde_json::to_value(value).map_err(|err| {
        minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson could not serialize value: {err}"),
        )
    })?;
    let ensure_ascii: Option<bool> = args.get("ensure_ascii")?;
    let sort_keys: Option<bool> = args.get("sort_keys")?;
    let _ = sort_keys;
    let separators: Option<JinjaValue> = args.get("separators")?;
    let indent = match positional_indent {
        Some(indent) => Some(indent),
        None => args.get("indent")?,
    };
    args.assert_all_used()?;
    let indent = match indent {
        None => None,
        Some(indent) if indent.is_none() => None,
        Some(indent) => Some(
            json_indent_unit(&indent)
                .map_err(|message| minijinja::Error::new(ErrorKind::InvalidOperation, message))?,
        ),
    };
    let (item_separator, key_separator) = if let Some(separators) = separators {
        let parts = separators
            .try_iter()
            .map_err(|_| {
                minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    "tojson separators must be a pair of strings",
                )
            })?
            .collect::<Vec<_>>();
        if parts.len() != 2 {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "tojson separators must be a pair of strings",
            ));
        }
        let item = parts[0].as_str().ok_or_else(|| {
            minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "tojson separators must be a pair of strings",
            )
        })?;
        let key = parts[1].as_str().ok_or_else(|| {
            minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "tojson separators must be a pair of strings",
            )
        })?;
        (item.to_string(), key.to_string())
    } else if indent.is_some() {
        (",".to_string(), ": ".to_string())
    } else {
        (", ".to_string(), ": ".to_string())
    };
    Ok(json_dumps_configured(
        &json,
        ensure_ascii.unwrap_or(false),
        &item_separator,
        &key_separator,
        indent.as_deref(),
        0,
    ))
}

fn json_indent_unit(value: &JinjaValue) -> Result<String, String> {
    if let Some(text) = value.as_str() {
        return Ok(text.to_string());
    }
    if let Ok(boolean) = bool::try_from(value.clone()) {
        return Ok(if boolean {
            " ".to_string()
        } else {
            String::new()
        });
    }
    if let Ok(number) = i64::try_from(value.clone()) {
        if number >= 0 {
            return Ok(" ".repeat(number as usize));
        }
    }
    Err("tojson indent must be a non-negative integer, boolean, or string".to_string())
}

/// `raise_exception(message)` global: abort rendering with the message as the
/// template refusal.
fn minijinja_raise_exception(message: String) -> Result<JinjaValue, minijinja::Error> {
    Err(minijinja::Error::new(
        ErrorKind::InvalidOperation,
        format!("{RAISE_EXCEPTION_MARKER}{message}"),
    ))
}

/// Compatibility for Python methods the shipped templates call. MiniJinja
/// covers most Jinja syntax itself; this callback adds `str.startswith`,
/// `str.endswith`, `str.strip`/`lstrip`/`rstrip`, `str.split`, `str.format`,
/// and `dict.get`/`dict.items`.
fn python_value_method(
    state: &minijinja::State,
    value: &JinjaValue,
    method: &str,
    args: &[JinjaValue],
) -> Result<JinjaValue, minijinja::Error> {
    if let Some(text) = value.as_str() {
        match method {
            "startswith" | "endswith" => {
                if args.len() != 1 {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!(
                            "{method}() takes exactly one argument ({} given)",
                            args.len()
                        ),
                    ));
                }
                let matched = if let Some(needle) = args[0].as_str() {
                    if method == "startswith" {
                        text.starts_with(needle)
                    } else {
                        text.ends_with(needle)
                    }
                } else {
                    let needles: Vec<String> = args[0]
                        .try_iter()
                        .map_err(|_| {
                            minijinja::Error::new(
                                ErrorKind::InvalidOperation,
                                format!(
                                    "{method}() argument must be a string or sequence of strings"
                                ),
                            )
                        })?
                        .map(|item| {
                            item.as_str().map(str::to_string).ok_or_else(|| {
                                minijinja::Error::new(
                                    ErrorKind::InvalidOperation,
                                    format!("{method}() sequence items must be strings"),
                                )
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    needles.iter().any(|needle| {
                        if method == "startswith" {
                            text.starts_with(needle)
                        } else {
                            text.ends_with(needle)
                        }
                    })
                };
                return Ok(JinjaValue::from(matched));
            }
            "strip" | "lstrip" | "rstrip" => {
                let chars = match args.first() {
                    None => None,
                    Some(value) if value.is_none() => None,
                    Some(value) => Some(value.as_str().ok_or_else(|| {
                        minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            format!("{method}() argument must be a string"),
                        )
                    })?),
                };
                let left = method != "rstrip";
                let right = method != "lstrip";
                let trimmed = strip_python(text, chars, left, right);
                return Ok(JinjaValue::from(trimmed.to_string()));
            }
            "split" => {
                let maxsplit = match args.get(1) {
                    None => None,
                    Some(value) => Some(value.clone().try_into().map_err(|_| {
                        minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            "split() maxsplit must be an integer",
                        )
                    })?),
                };
                let maxsplit: Option<i64> = maxsplit;
                let parts: Vec<String> = match args.first() {
                    None => text.split_whitespace().map(str::to_string).collect(),
                    Some(value) if value.is_none() => {
                        text.split_whitespace().map(str::to_string).collect()
                    }
                    Some(value) => {
                        let separator = value.as_str().ok_or_else(|| {
                            minijinja::Error::new(
                                ErrorKind::InvalidOperation,
                                "split() separator must be a string",
                            )
                        })?;
                        if separator.is_empty() {
                            return Err(minijinja::Error::new(
                                ErrorKind::InvalidOperation,
                                "empty separator",
                            ));
                        }
                        match maxsplit {
                            Some(limit) if limit >= 0 => text
                                .splitn(limit as usize + 1, separator)
                                .map(str::to_string)
                                .collect(),
                            _ => text.split(separator).map(str::to_string).collect(),
                        }
                    }
                };
                return Ok(JinjaValue::from(parts));
            }
            "replace" => {
                if args.len() < 2 || args.len() > 3 {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "replace() takes two or three arguments",
                    ));
                }
                let old = args[0].as_str().ok_or_else(|| {
                    minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "replace() arguments must be strings",
                    )
                })?;
                let new = args[1].as_str().ok_or_else(|| {
                    minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "replace() arguments must be strings",
                    )
                })?;
                if let Some(count) = args.get(2) {
                    let count: i64 = count.clone().try_into().map_err(|_| {
                        minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            "replace() count must be an integer",
                        )
                    })?;
                    let replaced = if count < 0 {
                        text.replace(old, new)
                    } else {
                        text.replacen(old, new, count as usize)
                    };
                    return Ok(JinjaValue::from(replaced));
                }
                return Ok(JinjaValue::from(text.replace(old, new)));
            }
            "lower" => return Ok(JinjaValue::from(text.to_lowercase())),
            "upper" => return Ok(JinjaValue::from(text.to_uppercase())),
            "join" => {
                if args.len() != 1 {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "join() takes exactly one argument",
                    ));
                }
                let items: Vec<String> = args[0]
                    .try_iter()
                    .map_err(|_| {
                        minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            "join() argument must be iterable",
                        )
                    })?
                    .map(|item| {
                        item.as_str().map(str::to_string).ok_or_else(|| {
                            minijinja::Error::new(
                                ErrorKind::InvalidOperation,
                                "join() items must be strings",
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                return Ok(JinjaValue::from(items.join(text)));
            }
            "rsplit" => {
                let maxsplit = match args.get(1) {
                    None => None,
                    Some(value) => Some(i64::try_from(value.clone()).map_err(|_| {
                        minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            "rsplit() maxsplit must be an integer",
                        )
                    })?),
                };
                let parts: Vec<String> = match args.first() {
                    None => text.split_whitespace().map(str::to_string).collect(),
                    Some(value) if value.is_none() => {
                        text.split_whitespace().map(str::to_string).collect()
                    }
                    Some(value) => {
                        let separator = value.as_str().ok_or_else(|| {
                            minijinja::Error::new(
                                ErrorKind::InvalidOperation,
                                "rsplit() separator must be a string",
                            )
                        })?;
                        if separator.is_empty() {
                            return Err(minijinja::Error::new(
                                ErrorKind::InvalidOperation,
                                "empty separator",
                            ));
                        }
                        match maxsplit {
                            Some(limit) if limit >= 0 => {
                                let split: Vec<&str> =
                                    text.rsplitn(limit as usize + 1, separator).collect();
                                split.into_iter().rev().map(str::to_string).collect()
                            }
                            _ => text.split(separator).map(str::to_string).collect(),
                        }
                    }
                };
                return Ok(JinjaValue::from(parts));
            }
            "splitlines" => {
                return Ok(JinjaValue::from(python_splitlines(text)));
            }
            "partition" | "rpartition" => {
                if args.len() != 1 {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("{method}() takes exactly one argument"),
                    ));
                }
                if args[0].is_none() {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("{method}() separator cannot be None"),
                    ));
                }
                let separator = args[0].as_str().ok_or_else(|| {
                    minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("{method}() separator must be a string"),
                    )
                })?;
                if separator.is_empty() {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "empty separator",
                    ));
                }
                let found = if method == "partition" {
                    text.find(separator)
                } else {
                    text.rfind(separator)
                };
                let parts: Vec<String> = match found {
                    Some(index) => vec![
                        text[..index].to_string(),
                        separator.to_string(),
                        text[index + separator.len()..].to_string(),
                    ],
                    None if method == "partition" => {
                        vec![text.to_string(), String::new(), String::new()]
                    }
                    None => vec![String::new(), String::new(), text.to_string()],
                };
                return Ok(JinjaValue::from(parts));
            }
            "find" | "rfind" | "index" | "rindex" => {
                if args.is_empty() || args.len() > 3 {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("{method}() takes one to three arguments"),
                    ));
                }
                let needle = args[0].as_str().ok_or_else(|| {
                    minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("{method}() substring must be a string"),
                    )
                })?;
                let start = python_optional_index(args.get(1), method)?;
                let end = python_optional_index(args.get(2), method)?;
                let found = python_find_chars(text, needle, start, end, method.starts_with('r'));
                if found < 0 && matches!(method, "index" | "rindex") {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "substring not found",
                    ));
                }
                return Ok(JinjaValue::from(found));
            }
            "count" => {
                if args.is_empty() || args.len() > 3 {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "count() takes one to three arguments",
                    ));
                }
                let needle = args[0].as_str().ok_or_else(|| {
                    minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "count() substring must be a string",
                    )
                })?;
                let start = python_optional_index(args.get(1), method)?;
                let end = python_optional_index(args.get(2), method)?;
                return Ok(JinjaValue::from(python_count_chars(
                    text, needle, start, end,
                )));
            }
            "title" => return Ok(JinjaValue::from(python_title_case(text))),
            "capitalize" => {
                let mut chars = text.chars();
                let result = match chars.next() {
                    Some(first) => {
                        first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase()
                    }
                    None => String::new(),
                };
                return Ok(JinjaValue::from(result));
            }
            "swapcase" => {
                let result: String = text
                    .chars()
                    .flat_map(|ch| {
                        if ch.is_uppercase() {
                            ch.to_lowercase().collect::<Vec<_>>()
                        } else {
                            ch.to_uppercase().collect::<Vec<_>>()
                        }
                    })
                    .collect();
                return Ok(JinjaValue::from(result));
            }
            "removeprefix" | "removesuffix" => {
                if args.len() != 1 {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("{method}() takes exactly one argument"),
                    ));
                }
                let needle = args[0].as_str().ok_or_else(|| {
                    minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("{method}() argument must be a string"),
                    )
                })?;
                let result = if method == "removeprefix" {
                    text.strip_prefix(needle).unwrap_or(text)
                } else {
                    text.strip_suffix(needle).unwrap_or(text)
                };
                return Ok(JinjaValue::from(result.to_string()));
            }
            "format" => return python_str_format(text, args),
            _ => {}
        }
    }
    if value.kind() == ValueKind::Map {
        match method {
            "items" => {
                if !args.is_empty() {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "items() takes no arguments",
                    ));
                }
                return state.apply_filter("items", std::slice::from_ref(value));
            }
            "keys" => {
                if !args.is_empty() {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "keys() takes no arguments",
                    ));
                }
                let keys: Vec<JinjaValue> = value
                    .try_iter()
                    .map_err(|_| minijinja::Error::from(ErrorKind::InvalidOperation))?
                    .collect();
                return Ok(keys.into_iter().collect());
            }
            "values" => {
                if !args.is_empty() {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "values() takes no arguments",
                    ));
                }
                let values: Vec<JinjaValue> = value
                    .try_iter()
                    .map_err(|_| minijinja::Error::from(ErrorKind::InvalidOperation))?
                    .map(|key| value.get_item(&key))
                    .collect::<Result<Vec<_>, _>>()?;
                return Ok(values.into_iter().collect());
            }
            "get" => {
                if args.is_empty() || args.len() > 2 {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "get() takes one or two arguments",
                    ));
                }
                let found = value.get_item(&args[0])?;
                if found.is_undefined() {
                    return Ok(args.get(1).cloned().unwrap_or_else(|| JinjaValue::from(())));
                }
                return Ok(found);
            }
            _ => {}
        }
    }
    Err(minijinja::Error::from(ErrorKind::UnknownMethod))
}

fn python_optional_index(
    value: Option<&JinjaValue>,
    method: &str,
) -> Result<Option<i64>, minijinja::Error> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_none() {
        return Ok(None);
    }
    i64::try_from(value.clone()).map(Some).map_err(|_| {
        minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("{method}() index must be an integer"),
        )
    })
}

fn python_slice_bounds(len: usize, start: Option<i64>, end: Option<i64>) -> (usize, usize) {
    fn norm(value: i64, len: usize) -> usize {
        let len_i = len as i64;
        let adjusted = if value < 0 { len_i + value } else { value };
        adjusted.clamp(0, len_i) as usize
    }
    let start = start.map(|value| norm(value, len)).unwrap_or(0);
    let end = end.map(|value| norm(value, len)).unwrap_or(len);
    (start, end.max(start).min(len))
}

fn python_find_chars(
    text: &str,
    needle: &str,
    start: Option<i64>,
    end: Option<i64>,
    reverse: bool,
) -> i64 {
    let chars: Vec<char> = text.chars().collect();
    let needle: Vec<char> = needle.chars().collect();
    let (start, end) = python_slice_bounds(chars.len(), start, end);
    if needle.is_empty() {
        return if reverse {
            end as i64
        } else if start <= end {
            start as i64
        } else {
            -1
        };
    }
    if needle.len() > end.saturating_sub(start) {
        return -1;
    }
    let last = end - needle.len();
    if reverse {
        for index in (start..=last).rev() {
            if chars[index..index + needle.len()] == needle[..] {
                return index as i64;
            }
        }
    } else {
        for index in start..=last {
            if chars[index..index + needle.len()] == needle[..] {
                return index as i64;
            }
        }
    }
    -1
}

fn python_count_chars(text: &str, needle: &str, start: Option<i64>, end: Option<i64>) -> i64 {
    let chars: Vec<char> = text.chars().collect();
    let needle: Vec<char> = needle.chars().collect();
    let (start, end) = python_slice_bounds(chars.len(), start, end);
    if needle.is_empty() {
        return (end.saturating_sub(start) + 1) as i64;
    }
    if needle.len() > end.saturating_sub(start) {
        return 0;
    }
    let mut count = 0_i64;
    let mut index = start;
    while index + needle.len() <= end {
        if chars[index..index + needle.len()] == needle[..] {
            count += 1;
            index += needle.len();
        } else {
            index += 1;
        }
    }
    count
}

fn python_splitlines(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                lines.push(std::mem::take(&mut current));
            }
            '\n' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => {
                lines.push(std::mem::take(&mut current));
            }
            _ => current.push(ch),
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

fn python_title_case(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut previous_is_cased = false;
    for ch in text.chars() {
        let cased = ch.is_alphabetic();
        if cased {
            if previous_is_cased {
                result.extend(ch.to_lowercase());
            } else {
                result.extend(ch.to_uppercase());
            }
        } else {
            result.push(ch);
        }
        previous_is_cased = cased;
    }
    result
}

fn strip_python<'a>(text: &'a str, chars: Option<&str>, left: bool, right: bool) -> &'a str {
    let mut result = text;
    if left {
        result = match chars {
            Some(chars) => result.trim_start_matches(|ch| chars.contains(ch)),
            None => result.trim_start(),
        };
    }
    if right {
        result = match chars {
            Some(chars) => result.trim_end_matches(|ch| chars.contains(ch)),
            None => result.trim_end(),
        };
    }
    result
}

fn python_str_format(text: &str, args: &[JinjaValue]) -> Result<JinjaValue, minijinja::Error> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut index = 0;
    let mut automatic = 0usize;
    while index < chars.len() {
        match chars[index] {
            '{' if chars.get(index + 1) == Some(&'{') => {
                out.push('{');
                index += 2;
            }
            '}' if chars.get(index + 1) == Some(&'}') => {
                out.push('}');
                index += 2;
            }
            '{' => {
                let mut end = index + 1;
                while end < chars.len() && chars[end] != '}' {
                    end += 1;
                }
                if end == chars.len() {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "unterminated format field",
                    ));
                }
                let field: String = chars[index + 1..end].iter().collect();
                let arg_index = if field.is_empty() {
                    let current = automatic;
                    automatic += 1;
                    current
                } else {
                    field.parse::<usize>().map_err(|_| {
                        minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            format!("unsupported format field {{{field}}}"),
                        )
                    })?
                };
                let value = args.get(arg_index).ok_or_else(|| {
                    minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "format() replacement index out of range",
                    )
                })?;
                match value.as_str() {
                    Some(value) => out.push_str(value),
                    None => out.push_str(&value.to_string()),
                }
                index = end + 1;
            }
            '}' => {
                return Err(minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    "single '}' encountered in format string",
                ));
            }
            ch => {
                out.push(ch);
                index += 1;
            }
        }
    }
    Ok(JinjaValue::from(out))
}

/// reference registers a no-op Jinja `{% generation %}` extension for
/// Hugging Face templates. MiniJinja has no extension API, so remove those
/// tags (honoring `-%}` / `{%-` whitespace control) before compiling.
fn strip_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut index = 0;
    let mut trim_leading = false;
    while index < source.len() {
        let rest = &source[index..];
        if trim_leading {
            let skipped = rest.len() - rest.trim_start().len();
            index += skipped;
            trim_leading = false;
            continue;
        }
        let Some(open) = rest.find("{%") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..open]);
        index += open;
        let rest = &source[index..];
        let Some(close) = rest.find("%}") else {
            out.push_str(rest);
            break;
        };
        let tag = &rest[..close + 2];
        let inner = &rest[2..close];
        let left_trim = inner.starts_with('-');
        let right_trim = inner.ends_with('-');
        let name = inner
            .trim_matches(|ch: char| ch == '-' || ch.is_whitespace())
            .to_string();
        if name == "generation" || name == "endgeneration" {
            if left_trim {
                while out.chars().last().is_some_and(char::is_whitespace) {
                    out.pop();
                }
            }
            if right_trim {
                trim_leading = true;
            }
            index += tag.len();
            continue;
        }
        out.push_str(tag);
        index += tag.len();
    }
    out
}

fn map_minijinja_error(err: minijinja::Error) -> TemplateError {
    if let Some(detail) = err.detail() {
        if let Some(message) = detail.strip_prefix(RAISE_EXCEPTION_MARKER) {
            return TemplateError::Render(message.to_string());
        }
    }
    TemplateError::Render(err.to_string())
}

/// Render messages with the deterministic ChatML fallback.
///
/// The returned string matches reference's default `chat_template.jinja` output
/// for the supported key set, apart from the documented gaps (most notably
/// sorted object key order inside `tojson`).
pub fn render_chat_template(
    messages: &[Value],
    tools: Option<&[Value]>,
    options: &RenderOptions,
) -> Result<String, TemplateError> {
    if messages.is_empty() {
        return Err(TemplateError::render("No messages provided."));
    }

    // Filter completed empty assistant turns, keeping the final message.
    let last_index = messages.len() - 1;
    let filtered: Vec<&Value> = messages
        .iter()
        .enumerate()
        .filter(|(index, message)| {
            options.keep_empty_turns
                || *index == last_index
                || !is_skippable_empty_assistant(message)
        })
        .map(|(_, message)| message)
        .collect();
    if filtered.is_empty() {
        return Err(TemplateError::render("No messages provided."));
    }

    // Leading system/developer messages are merged into one system turn.
    let mut system_parts: Vec<String> = Vec::new();
    let mut num_sys = 0usize;
    for (index, message) in filtered.iter().enumerate() {
        if index != num_sys {
            break;
        }
        let role = role_of(message);
        if role == Some(SYSTEM_ROLE) || role == Some("developer") {
            let mut state = RenderState::default();
            let content = render_content(
                message.get("content"),
                true,
                false,
                &mut state,
                options.add_vision_id,
            )?;
            let trimmed = content.trim();
            if !trimmed.is_empty() {
                system_parts.push(trimmed.to_owned());
            }
            num_sys += 1;
        } else {
            break;
        }
    }
    let merged_system = system_parts.join("\n");

    let reasoning = reasoning_instructions(options)?;
    let tools_present = tools.map(|items| !items.is_empty()).unwrap_or(false);
    let mut rendered = String::new();

    if tools_present {
        rendered.push_str(CHATML_START);
        rendered.push_str("system\n");
        if !reasoning.is_empty() {
            rendered.push_str(&reasoning);
            rendered.push_str("\n\n");
        }
        rendered.push_str(TOOLS_PREFIX);
        for tool in tools.unwrap_or(&[]) {
            rendered.push('\n');
            rendered.push_str(&python_json_dumps(tool));
        }
        rendered.push_str(TOOLS_SUFFIX);
        if !merged_system.is_empty() {
            rendered.push_str("\n\n");
            rendered.push_str(&merged_system);
        }
        rendered.push_str(CHATML_END);
        rendered.push('\n');
    } else if !merged_system.is_empty() {
        rendered.push_str(CHATML_START);
        rendered.push_str("system\n");
        if !reasoning.is_empty() {
            rendered.push_str(&reasoning);
            rendered.push_str("\n\n");
        }
        rendered.push_str(&merged_system);
        rendered.push_str(CHATML_END);
        rendered.push('\n');
    } else if !reasoning.is_empty() {
        rendered.push_str(CHATML_START);
        rendered.push_str("system\n");
        rendered.push_str(&reasoning);
        rendered.push_str(CHATML_END);
        rendered.push('\n');
    }

    // Last real user query: scan backwards over user messages that are not a
    // whole `<tool_response>...</tool_response>` turn.
    let mut last_query_index = filtered.len() - 1;
    let mut multi_step_tool = true;
    for (index, message) in filtered.iter().enumerate().rev() {
        if multi_step_tool && role_of(message) == Some(USER_ROLE) {
            let mut state = RenderState::default();
            let content = render_content(
                message.get("content"),
                false,
                false,
                &mut state,
                options.add_vision_id,
            )?;
            let content = content.trim();
            if !(content.starts_with(TOOL_RESPONSE_OPEN) && content.ends_with(TOOL_RESPONSE_CLOSE))
            {
                multi_step_tool = false;
                last_query_index = index;
            }
        }
    }

    let mut state = RenderState::default();
    for (index, message) in filtered.iter().enumerate() {
        if index < num_sys {
            continue;
        }
        let role = role_of(message);
        let content = render_content(
            message.get("content"),
            false,
            true,
            &mut state,
            options.add_vision_id,
        )?;
        let content = content.trim();

        match role {
            Some(SYSTEM_ROLE) | Some("developer") => {
                return Err(TemplateError::render(
                    "System message must be at the beginning.",
                ));
            }
            Some(USER_ROLE) => {
                rendered.push_str(CHATML_START);
                rendered.push_str("user\n");
                rendered.push_str(content);
                rendered.push_str(CHATML_END);
                rendered.push('\n');
            }
            Some(ASSISTANT_ROLE) => {
                let reasoning_content = message
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                rendered.push_str(CHATML_START);
                rendered.push_str("assistant\n");
                let preserve = options.preserve_thinking != Some(false) || index > last_query_index;
                if preserve {
                    rendered.push_str("<think>\n");
                    rendered.push_str(reasoning_content);
                    rendered.push_str("\n</think>\n\n");
                    rendered.push_str(content);
                } else {
                    rendered.push_str(content);
                }
                match message.get("tool_calls") {
                    Some(Value::Array(calls)) if !calls.is_empty() => {
                        rendered.push_str(&render_tool_calls(calls, content)?);
                    }
                    Some(Value::String(text)) if !text.is_empty() => {
                        return Err(TemplateError::render(
                            "Tool call is missing a function name.",
                        ));
                    }
                    _ => {}
                }
                rendered.push_str(CHATML_END);
                rendered.push('\n');
            }
            Some(TOOL_ROLE) => {
                let prev_is_tool = index > 0 && role_of(filtered[index - 1]) == Some(TOOL_ROLE);
                if !prev_is_tool {
                    rendered.push_str(CHATML_START);
                    rendered.push_str("user");
                }
                rendered.push_str("\n<tool_response>\n");
                rendered.push_str(content);
                rendered.push_str("\n</tool_response>");
                let next_is_tool =
                    index + 1 < filtered.len() && role_of(filtered[index + 1]) == Some(TOOL_ROLE);
                if index + 1 == filtered.len() || !next_is_tool {
                    rendered.push_str(CHATML_END);
                    rendered.push('\n');
                }
            }
            _ => {
                return Err(TemplateError::render("Unexpected message role."));
            }
        }
    }

    if options.add_generation_prompt {
        rendered.push_str(CHATML_START);
        rendered.push_str("assistant\n");
        if options.enable_thinking == Some(false) {
            rendered.push_str("<think>\n\n</think>\n\n");
        } else {
            rendered.push_str("<think>\n");
        }
    }

    Ok(rendered)
}

#[derive(Default)]
struct RenderState {
    image_count: usize,
    video_count: usize,
}

fn reasoning_instructions(options: &RenderOptions) -> Result<String, TemplateError> {
    if options.enable_thinking == Some(false) {
        return Ok(String::new());
    }
    let original = options.reasoning_effort.as_deref();
    let mut resolved = original.unwrap_or("xhigh");
    if resolved == "high" {
        resolved = "xhigh";
    }
    match resolved {
        "xhigh" => Ok(REASONING_XHIGH.to_owned()),
        "low" => Ok(REASONING_LOW.to_owned()),
        "medium" => Ok(String::new()),
        _ => Err(TemplateError::render(format!(
            "Unexpected reasoning effort {}. Supported types are xhigh (default), medium, and low.",
            original.unwrap_or("")
        ))),
    }
}

fn is_skippable_empty_assistant(message: &Value) -> bool {
    role_of(message) == Some(ASSISTANT_ROLE)
        && text_of(message.get("content")).trim().is_empty()
        && !has_image(message.get("content"))
        && !message.get("tool_calls").map(is_truthy).unwrap_or(false)
}

fn role_of(message: &Value) -> Option<&str> {
    message.get("role").and_then(Value::as_str)
}

fn render_tool_calls(calls: &[Value], content: &str) -> Result<String, TemplateError> {
    let mut out = String::new();
    for (loop_index, call) in calls.iter().enumerate() {
        let missing_name = || TemplateError::render("Tool call is missing a function name.");
        let call_object = call.as_object().ok_or_else(&missing_name)?;
        let function = call_object.get("function").unwrap_or(call);
        let function_object = function.as_object().ok_or_else(&missing_name)?;
        let name = match function_object.get("name") {
            Some(Value::String(name)) => name.as_str(),
            Some(Value::Null) | None => return Err(missing_name()),
            Some(_) => {
                return Err(TemplateError::render(
                    "Tool call function name must be a string.",
                ));
            }
        };

        if loop_index == 0 {
            if !content.is_empty() {
                out.push_str("\n\n<tool_call>\n<function=");
            } else {
                out.push_str("<tool_call>\n<function=");
            }
        } else {
            out.push_str("\n<tool_call>\n<function=");
        }
        out.push_str(name);
        out.push_str(">\n");

        match function_object.get("arguments") {
            Some(Value::Object(arguments)) => {
                for (key, value) in arguments {
                    out.push_str(&format!("<parameter={key}>\n"));
                    match value {
                        Value::String(text) => out.push_str(text),
                        other => out.push_str(&python_json_dumps(other)),
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            Some(Value::String(arguments)) => {
                if !arguments.trim().is_empty() {
                    return Err(TemplateError::render(format!(
                        "Tool call arguments for function \"{name}\" were passed as a JSON string. Parse them into an object before calling apply_chat_template."
                    )));
                }
            }
            Some(Value::Null) | None => {}
            Some(_) => {
                return Err(TemplateError::render(format!(
                    "Tool call arguments for function \"{name}\" must be an object/mapping or a JSON string."
                )));
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(out)
}

/// Render one message's content like the template's `render_content` macro.
///
/// Strings pass through; a list of parts renders image/video placeholders and
/// `text` fields in order; null/absent is empty; other shapes are errors.
/// System content rejects images and videos.
fn render_content(
    content: Option<&Value>,
    system_content: bool,
    count_vision: bool,
    state: &mut RenderState,
    add_vision_id: bool,
) -> Result<String, TemplateError> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(items)) => {
            let mut out = String::new();
            for item in items {
                let Some(object) = item.as_object() else {
                    return Err(TemplateError::render("Unexpected item type in content."));
                };
                let kind = object.get("type").and_then(Value::as_str);
                let is_image = object.contains_key("image")
                    || object.contains_key("image_url")
                    || kind == Some("image");
                let is_video = object.contains_key("video") || kind == Some("video");
                if is_image {
                    if system_content {
                        return Err(TemplateError::render(
                            "System message cannot contain images.",
                        ));
                    }
                    if count_vision {
                        state.image_count += 1;
                    }
                    if add_vision_id {
                        out.push_str(&format!("Picture {}: ", state.image_count));
                    }
                    out.push_str(IMAGE_TOKEN);
                } else if is_video {
                    if system_content {
                        return Err(TemplateError::render(
                            "System message cannot contain videos.",
                        ));
                    }
                    if count_vision {
                        state.video_count += 1;
                    }
                    if add_vision_id {
                        out.push_str(&format!("Video {}: ", state.video_count));
                    }
                    out.push_str(VIDEO_TOKEN);
                } else if let Some(text) = object.get("text") {
                    out.push_str(&python_string(text));
                } else {
                    return Err(TemplateError::render("Unexpected item type in content."));
                }
            }
            Ok(out)
        }
        Some(_) => Err(TemplateError::render("Unexpected content type.")),
    }
}

fn has_tag(value: &Value, tags: &[(String, String)]) -> bool {
    match value {
        Value::String(text) => tags.iter().any(|(tag, _)| text.contains(tag)),
        Value::Array(items) => items.iter().any(|item| has_tag(item, tags)),
        Value::Object(map) => map.values().any(|item| has_tag(item, tags)),
        _ => false,
    }
}

fn mark_text(text: &str, tags: &[(String, String)]) -> String {
    let mut out = text.to_owned();
    for (tag, mark) in tags {
        out = out.replace(tag, mark);
    }
    out
}

fn mark_deep(value: &Value, tags: &[(String, String)]) -> Value {
    match value {
        Value::String(text) => Value::String(mark_text(text, tags)),
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| mark_deep(item, tags)).collect())
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, item)| (key.clone(), mark_deep(item, tags)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// All literal tags in reference's default order (`THINK_TAGS`, `VISION_TAGS`,
/// `TOOL_LITERAL_TAGS`).
pub fn default_literal_tags() -> Vec<(String, String)> {
    THINK_TAGS
        .iter()
        .chain(VISION_TAGS.iter())
        .chain(TOOL_LITERAL_TAGS.iter())
        .map(|(tag, mark)| ((*tag).to_owned(), (*mark).to_owned()))
        .collect()
}

/// Build the literal-tag table for a given tokenizer control-token list,
/// mirroring reference's `literal_tags(controls)`.
///
/// A tag already in the default table keeps its mark; every other control
/// token gets the next private-use mark from `CONTROL_MARK0`, and the result
/// is sorted longest-tag-first (Python string length) like the reference.
pub fn literal_tags(controls: &[String]) -> Vec<(String, String)> {
    let mut tags = default_literal_tags();
    let mut next = CONTROL_MARK0;
    for control in controls {
        if tags.iter().any(|(tag, _)| tag == control) {
            continue;
        }
        if next < 0x10FFFE {
            if let Some(ch) = char::from_u32(next) {
                tags.push((control.clone(), ch.to_string()));
            }
        }
        next += 1;
    }
    tags.sort_by_key(|a| std::cmp::Reverse(a.0.chars().count()));
    tags
}

/// Result of [`mark_think_literals`].
#[derive(Debug, Clone, PartialEq)]
pub struct MarkedPrompt {
    /// Messages with literal tags replaced by their private-use marks.
    pub messages: Vec<Value>,
    /// Tools with literal tags replaced by their private-use marks.
    pub tools: Option<Vec<Value>>,
    /// Whether any tag was present and the prompt changed.
    pub changed: bool,
}

/// Swap literal special-token text in messages/tools for private-use marks,
/// mirroring reference's `mark_think_literals`.
///
/// A user message wholly wrapped in `<tool_response>...</tool_response>`
/// keeps that outer pair as the template-recognizable tool-result turn and
/// marks only its inside. An assistant message whose content opens with a
/// whole `<think>...</think>` block keeps that block's outer tags as the
/// model's real markers and marks its inside and tail.
pub fn mark_think_literals(
    messages: &[Value],
    tools: Option<&[Value]>,
    tags: &[(String, String)],
) -> MarkedPrompt {
    let any_tag = messages.iter().any(|message| has_tag(message, tags))
        || tools
            .map(|items| items.iter().any(|tool| has_tag(tool, tags)))
            .unwrap_or(false);
    if !any_tag {
        return MarkedPrompt {
            messages: messages.to_vec(),
            tools: tools.map(|items| items.to_vec()),
            changed: false,
        };
    }

    let own: Vec<(String, String)> = tags
        .iter()
        .filter(|(tag, _)| {
            !TOOL_LITERAL_TAGS
                .iter()
                .any(|(tool_tag, _)| tool_tag == tag)
        })
        .cloned()
        .collect();

    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        let role = role_of(message).map(str::to_owned);
        let original_content = message.get("content").cloned();
        let mut marked = message.clone();
        let mine: &[(String, String)] = if role.as_deref() == Some(ASSISTANT_ROLE) {
            &own
        } else {
            tags
        };
        if let Some(object) = marked.as_object_mut() {
            for (key, value) in object.iter_mut() {
                if key != "role" {
                    *value = mark_deep(value, mine);
                }
            }
        }

        if role.as_deref() == Some(USER_ROLE) {
            if let Some(kept) = keep_tool_result_wrap(original_content.as_ref(), tags) {
                if let Some(object) = marked.as_object_mut() {
                    object.insert("content".to_owned(), kept);
                }
            }
        }

        if role.as_deref() == Some(ASSISTANT_ROLE) {
            if let Some(Value::String(content)) = &original_content {
                if content.trim_start().starts_with(THINK_START) && content.contains(THINK_END) {
                    let open_end = content
                        .find(THINK_START)
                        .map(|index| index + THINK_START.len())
                        .unwrap_or(0);
                    if let Some(close_index) = content.find(THINK_END) {
                        if close_index >= open_end {
                            let rebuilt = format!(
                                "{}{}{}{}",
                                &content[..open_end],
                                mark_text(&content[open_end..close_index], &own),
                                THINK_END,
                                mark_text(&content[close_index + THINK_END.len()..], &own),
                            );
                            if let Some(object) = marked.as_object_mut() {
                                object.insert("content".to_owned(), Value::String(rebuilt));
                            }
                        }
                    }
                }
            }
        }
        out.push(marked);
    }

    let marked_tools = tools.map(|items| {
        items
            .iter()
            .map(|tool| mark_deep(tool, tags))
            .collect::<Vec<Value>>()
    });
    MarkedPrompt {
        messages: out,
        tools: marked_tools,
        changed: true,
    }
}

fn keep_tool_result_wrap(content: Option<&Value>, tags: &[(String, String)]) -> Option<Value> {
    fn wrap(text: &str, first: bool, last: bool, tags: &[(String, String)]) -> Option<String> {
        let open = TOOL_RESPONSE_OPEN;
        let close = TOOL_RESPONSE_CLOSE;
        let start = if first {
            text.find(open).map(|index| index + open.len())?
        } else {
            0
        };
        let end = if last { text.rfind(close)? } else { text.len() };
        let head = if first {
            format!("{}{}", mark_text(&text[..start - open.len()], tags), open)
        } else {
            String::new()
        };
        let tail = if last {
            format!("{}{}", close, mark_text(&text[end + close.len()..], tags))
        } else {
            String::new()
        };
        Some(format!(
            "{}{}{}",
            head,
            mark_text(&text[start..end], tags),
            tail
        ))
    }

    let body = match content? {
        Value::String(text) => {
            let body = text.trim();
            if body.len() < TOOL_RESPONSE_OPEN.len() + TOOL_RESPONSE_CLOSE.len()
                || !body.starts_with(TOOL_RESPONSE_OPEN)
                || !body.ends_with(TOOL_RESPONSE_CLOSE)
            {
                return None;
            }
            return Some(Value::String(wrap(text, true, true, tags)?));
        }
        Value::Array(items) => items,
        _ => return None,
    };
    if body.is_empty()
        || !body.iter().all(|item| {
            item.as_object()
                .map(|o| o.contains_key("text"))
                .unwrap_or(false)
        })
    {
        return None;
    }
    let mut texts: Vec<&str> = Vec::with_capacity(body.len());
    for item in body {
        let text = item.get("text")?.as_str()?;
        texts.push(text);
    }
    let joined = texts.concat();
    let trimmed = joined.trim();
    if trimmed.len() < TOOL_RESPONSE_OPEN.len() + TOOL_RESPONSE_CLOSE.len()
        || !trimmed.starts_with(TOOL_RESPONSE_OPEN)
        || !trimmed.ends_with(TOOL_RESPONSE_CLOSE)
    {
        return None;
    }
    let first_text = *texts.first()?;
    let last_text = *texts.last()?;
    if !first_text.trim_start().starts_with(TOOL_RESPONSE_OPEN)
        || !last_text.trim_end().ends_with(TOOL_RESPONSE_CLOSE)
    {
        return None;
    }
    if body.len() == 1 {
        let mut item = body[0].clone();
        if let Some(object) = item.as_object_mut() {
            object.insert(
                "text".to_owned(),
                Value::String(wrap(first_text, true, true, tags)?),
            );
        }
        return Some(Value::Array(vec![item]));
    }

    let mut out = Vec::with_capacity(body.len());
    let mut first = body[0].clone();
    if let Some(object) = first.as_object_mut() {
        object.insert(
            "text".to_owned(),
            Value::String(wrap(first_text, true, false, tags)?),
        );
    }
    out.push(first);
    for item in &body[1..body.len() - 1] {
        out.push(mark_deep(item, tags));
    }
    let mut last = body[body.len() - 1].clone();
    if let Some(object) = last.as_object_mut() {
        object.insert(
            "text".to_owned(),
            Value::String(wrap(last_text, false, true, tags)?),
        );
    }
    out.push(last);
    Some(Value::Array(out))
}

/// Turn the private-use marks back into tag text and report each restored
/// tag's `(start, end)` character offsets (Python string indices), mirroring
/// reference's `unmark_think_literals`.
pub fn unmark_think_literals(
    prompt: &str,
    tags: &[(String, String)],
) -> (String, Vec<(usize, usize)>) {
    let mut marks: HashMap<char, &str> = HashMap::new();
    for (tag, mark) in tags {
        let mut chars = mark.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            marks.insert(ch, tag.as_str());
        }
    }

    let mut out = String::new();
    let mut spans = Vec::new();
    let mut last_end = 0usize;
    let mut char_count = 0usize;
    for (index, ch) in prompt.char_indices() {
        let Some(tag) = marks.get(&ch) else {
            continue;
        };
        out.push_str(&prompt[last_end..index]);
        char_count += prompt[last_end..index].chars().count();
        let start = char_count;
        out.push_str(tag);
        let length = tag.chars().count();
        spans.push((start, start + length));
        char_count += length;
        last_end = index + ch.len_utf8();
    }
    out.push_str(&prompt[last_end..]);
    (out, spans)
}

fn object_list(
    value: Option<&Value>,
    name: &str,
) -> Result<Vec<Map<String, Value>>, TemplateError> {
    let decoded;
    let source = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(text)) => {
            decoded = serde_json::from_str::<Value>(text).map_err(|_| {
                TemplateError::invalid(format!(
                    "{name} must be a list of objects (a string was sent that is not JSON)"
                ))
            })?;
            &decoded
        }
        Some(value) => value,
    };
    let items = source
        .as_array()
        .ok_or_else(|| TemplateError::invalid(format!("{name} must be a list of objects")))?;
    items
        .iter()
        .map(|item| {
            item.as_object()
                .cloned()
                .ok_or_else(|| TemplateError::invalid(format!("{name} must be a list of objects")))
        })
        .collect()
}

fn is_text_part_type(part_type: Option<&Value>) -> bool {
    match part_type {
        None => true,
        Some(Value::String(name)) => name == "text" || name == "input_text",
        Some(_) => false,
    }
}

/// Extract the textual content of a message content value (`_text_of`).
pub fn text_of(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => {
            let mut out = String::new();
            for part in items {
                let Some(object) = part.as_object() else {
                    continue;
                };
                if is_text_part_type(object.get("type")) {
                    if let Some(text) = object.get("text") {
                        out.push_str(&python_string(text));
                    }
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Whether a content value carries an image part (`_has_image`).
pub fn has_image(content: Option<&Value>) -> bool {
    match content {
        Some(Value::Array(items)) => items.iter().any(|item| {
            item.get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind == "image_url" || kind == "input_image" || kind == "image")
        }),
        _ => false,
    }
}

fn image_source(part: &Map<String, Value>) -> String {
    if part.get("type").and_then(Value::as_str) == Some("image") {
        let source = part.get("source").and_then(Value::as_object);
        let Some(source) = source else {
            return String::new();
        };
        if source.get("type").and_then(Value::as_str) == Some("base64") {
            let media_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("image/png");
            let data = source.get("data").and_then(Value::as_str).unwrap_or("");
            return format!("data:{media_type};base64,{data}");
        }
        return source
            .get("url")
            .or_else(|| source.get("path"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
    }
    let url = part.get("image_url");
    match url {
        Some(Value::String(url)) => url.clone(),
        Some(Value::Object(map)) => map
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        _ => String::new(),
    }
}

const IMAGE_MEDIA_KINDS: &[&str] = &["image_url", "input_image", "image"];
const VIDEO_MEDIA_KINDS: &[&str] = &["video_url", "input_video", "video"];
const AUDIO_MEDIA_KINDS: &[&str] = &["audio_url", "input_audio", "audio"];
const VISION_MEDIA_KINDS: &[&str] = &[
    "image_url",
    "input_image",
    "image",
    "video_url",
    "input_video",
    "video",
];
const AUDIO_VISION_MEDIA_KINDS: &[&str] = &[
    "image_url",
    "input_image",
    "image",
    "video_url",
    "input_video",
    "video",
    "audio_url",
    "input_audio",
    "audio",
];

fn media_kinds_for_dialect(dialect: TemplateDialect) -> &'static [&'static str] {
    match dialect {
        TemplateDialect::Qwen4 => AUDIO_VISION_MEDIA_KINDS,
        TemplateDialect::Default | TemplateDialect::Hy4 | TemplateDialect::Ling32 => {
            VISION_MEDIA_KINDS
        }
        TemplateDialect::Inkling2 | TemplateDialect::Other => IMAGE_MEDIA_KINDS,
    }
}

fn media_source(part: &Map<String, Value>, keys: &[&str]) -> String {
    for key in keys {
        if let Some(value) = part.get(*key) {
            match value {
                Value::String(url) => return url.clone(),
                Value::Object(map) => {
                    if let Some(url) = map.get("url").and_then(Value::as_str) {
                        return url.to_owned();
                    }
                    if let Some(data) = map.get("data").and_then(Value::as_str) {
                        return data.to_owned();
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(source) = part.get("source").and_then(Value::as_object) {
        if let Some(url) = source
            .get("url")
            .or_else(|| source.get("path"))
            .and_then(Value::as_str)
        {
            return url.to_owned();
        }
        if let Some(data) = source.get("data").and_then(Value::as_str) {
            let media_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("application/octet-stream");
            return format!("data:{media_type};base64,{data}");
        }
    }
    part.get("source")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

/// Template content for a message: a string when it has no media part in
/// `media_kinds`, otherwise an ordered list of text/image/video/audio items.
fn parts_of_with_media(content: &Value, media_kinds: &[&str]) -> Value {
    let has_media = content.as_array().is_some_and(|parts| {
        parts.iter().any(|part| {
            part.get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| media_kinds.contains(&kind))
        })
    });
    if !has_media {
        return Value::String(text_of(Some(content)));
    }
    let mut items = Vec::new();
    if let Value::Array(parts) = content {
        for part in parts {
            let Some(object) = part.as_object() else {
                continue;
            };
            let kind = object.get("type").and_then(Value::as_str);
            if kind.is_some_and(|kind| IMAGE_MEDIA_KINDS.contains(&kind)) {
                items.push(json!({
                    "type": "image",
                    "source": image_source(object),
                }));
            } else if kind.is_some_and(|kind| VIDEO_MEDIA_KINDS.contains(&kind)) {
                items.push(json!({
                    "type": "video",
                    "source": media_source(object, &["video_url", "input_video", "video"]),
                }));
            } else if kind.is_some_and(|kind| AUDIO_MEDIA_KINDS.contains(&kind)) {
                items.push(json!({
                    "type": "audio",
                    "source": media_source(object, &["audio_url", "input_audio", "audio"]),
                }));
            } else if is_text_part_type(object.get("type")) && object.contains_key("text") {
                items.push(json!({
                    "type": "text",
                    "text": python_string(object.get("text").unwrap_or(&Value::Null)),
                }));
            }
        }
    }
    Value::Array(items)
}

fn check_parts(
    content: Option<&Value>,
    path: &str,
    kinds: &[&str],
) -> Result<Value, TemplateError> {
    match content {
        None | Some(Value::Null) => Ok(Value::Null),
        Some(Value::String(_)) => Ok(content.cloned().unwrap_or(Value::Null)),
        Some(Value::Array(items)) => {
            let mut out = items.clone();
            for (index, part) in items.iter().enumerate() {
                let Some(object) = part.as_object() else {
                    continue;
                };
                let part_type = object.get("type");
                if is_text_part_type(part_type) {
                    if let Some(text) = object.get("text") {
                        if !text.is_string() {
                            return Err(TemplateError::invalid(format!(
                                "{path}[{index}].text must be a string"
                            )));
                        }
                    }
                }
                if part_type.and_then(Value::as_str) == Some("refusal") {
                    let refusal = match object.get("refusal") {
                        Some(Value::String(text)) => text.clone(),
                        Some(value) if !is_truthy(value) => String::new(),
                        None | Some(Value::Null) => String::new(),
                        Some(_) => {
                            return Err(TemplateError::invalid(format!(
                                "{path}[{index}].refusal must be a string"
                            )));
                        }
                    };
                    out[index] = json!({ "type": "text", "text": refusal });
                } else {
                    let allowed = match part_type {
                        None => true,
                        Some(Value::String(name)) => kinds.iter().any(|kind| kind == name),
                        Some(_) => false,
                    };
                    let _ = allowed; // Unknown parts stay in the list; parts_of drops them.
                }
            }
            Ok(Value::Array(out))
        }
        Some(_) => Err(TemplateError::invalid(format!(
            "{path} must be a string or an array of content parts"
        ))),
    }
}

/// Normalize OpenAI Chat Completions `messages` into template messages,
/// mirroring reference's `openai_to_messages` message loop, tool-result ordering
/// and late-system conversion.
///
/// `developer` becomes `system`; text/refusal parts become text; images are
/// kept as `{type: image, source}` parts for user/tool/assistant messages;
/// tool-call arguments are parsed into JSON objects; consecutive tool results
/// with complete, unambiguous call ids are reordered to call order; and a
/// system message after the first becomes a user message.
pub fn normalize_openai_messages(messages: Option<&Value>) -> Result<Vec<Value>, TemplateError> {
    normalize_openai_messages_with_media(messages, IMAGE_MEDIA_KINDS)
}

/// Media-aware normalization used by [`ChatTemplate`] for the template's
/// dialect: Qwen4 keeps audio, default/Hy4/Ling32 keep video, Inkling keeps
/// images only. The public [`normalize_openai_messages`] retains reference's
/// image-only reference behavior.
pub fn normalize_openai_messages_with_media(
    messages: Option<&Value>,
    media_kinds: &[&str],
) -> Result<Vec<Value>, TemplateError> {
    let raw = object_list(messages, "messages")?;
    let mut out_messages = Vec::with_capacity(raw.len());
    for (index, raw_message) in raw.iter().enumerate() {
        let mut role = raw_message.get("role").cloned().unwrap_or(Value::Null);
        if role == Value::String("developer".to_owned()) {
            role = Value::String(SYSTEM_ROLE.to_owned());
        }
        let role_name = role.as_str();
        let images = matches!(
            role_name,
            Some(USER_ROLE) | Some(TOOL_ROLE) | Some(ASSISTANT_ROLE)
        );
        let mut kinds: Vec<&str> = vec!["text", "input_text"];
        if images {
            kinds.extend_from_slice(media_kinds);
        }
        let content = check_parts(
            raw_message.get("content"),
            &format!("messages[{index}].content"),
            &kinds,
        )?;
        let normalized_content = if images {
            parts_of_with_media(&content, media_kinds)
        } else {
            Value::String(text_of(Some(&content)))
        };

        let mut out = Map::new();
        out.insert("role".to_owned(), role.clone());
        out.insert("content".to_owned(), normalized_content);
        if role_name == Some(TOOL_ROLE) {
            out.insert(
                "_call_id".to_owned(),
                raw_message
                    .get("tool_call_id")
                    .cloned()
                    .unwrap_or(Value::Null),
            );
        }
        if let Some(reasoning) = raw_message.get("reasoning_content") {
            if is_truthy(reasoning) {
                out.insert("reasoning_content".to_owned(), reasoning.clone());
            }
        }
        if raw_message
            .get("tool_calls")
            .map(is_truthy)
            .unwrap_or(false)
        {
            let calls = object_list(raw_message.get("tool_calls"), "tool_calls")?;
            let mut normalized_calls = Vec::with_capacity(calls.len());
            for call in calls {
                let function = call
                    .get("function")
                    .cloned()
                    .unwrap_or_else(|| Value::Object(call.clone()));
                let function_object = function.as_object().ok_or_else(|| {
                    TemplateError::invalid(
                        "tool_calls must be a list of objects (each with a \"function\" object)",
                    )
                })?;
                let name = function_object.get("name").cloned().unwrap_or(Value::Null);
                let arguments = tool_arguments(function_object.get("arguments"))?;
                normalized_calls.push(json!({
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    },
                    "_call_id": call.get("id").cloned().unwrap_or(Value::Null),
                }));
            }
            out.insert("tool_calls".to_owned(), Value::Array(normalized_calls));
        }
        out_messages.push(Value::Object(out));
    }

    order_chat_tool_results(&mut out_messages);
    let messages = late_system_to_user(&out_messages);
    if env_to_user_enabled() {
        Ok(env_to_user(messages))
    } else {
        Ok(messages)
    }
}

pub(crate) fn env_to_user_enabled() -> bool {
    std::env::var("BITINF_ENV_TO_USER")
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Opt-in config `env_to_user`: move opencode's `<env>...</env>` block from the
/// first system message to the front of the first user message, keeping the
/// system turn stable for prefix caching. `enabled=false` is a no-op.
pub fn env_to_user(mut messages: Vec<Value>) -> Vec<Value> {
    if messages.len() < 2 || role_of(&messages[0]) != Some(SYSTEM_ROLE) {
        return messages;
    }
    let Some(system) = messages[0]
        .get("content")
        .and_then(Value::as_str)
        .map(str::to_string)
    else {
        return messages;
    };
    let Some(env_start) = system.find("<env>\n") else {
        return messages;
    };
    let Some(env_end_rel) = system[env_start..].find("</env>") else {
        return messages;
    };
    let env_end = env_start + env_end_rel + "</env>".len();
    let before_env = system[..env_start].trim_end_matches('\n');
    let line_start = before_env.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let mut start = env_start;
    if before_env[line_start..].ends_with("environment you are running in:") {
        start = line_start;
    }
    let mut block = system[start..env_end].trim_end_matches('\n').to_string();
    let mut rest = String::new();
    rest.push_str(&system[..start]);
    rest.push_str(&system[env_end..].trim_start_matches('\n'));
    let first_user = messages
        .iter_mut()
        .skip(1)
        .find(|message| role_of(message) == Some(USER_ROLE));
    let Some(user) = first_user else {
        return messages;
    };
    let Some(content) = user.get("content").cloned() else {
        return messages;
    };
    let new_content = match content {
        Value::String(text) => Value::String(format!("{block}\n\n{text}")),
        Value::Array(mut parts) => {
            block.push_str("\n\n");
            parts.insert(0, json!({"type": "text", "text": block}));
            Value::Array(parts)
        }
        _ => return messages,
    };
    user["content"] = new_content;
    if let Some(object) = messages[0].as_object_mut() {
        object.insert("content".to_string(), Value::String(rest));
    }
    messages
}

fn order_chat_tool_results(messages: &mut [Value]) {
    let mut index = 0usize;
    while index < messages.len() {
        if role_of(&messages[index]) != Some(TOOL_ROLE) {
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while end < messages.len() && role_of(&messages[end]) == Some(TOOL_ROLE) {
            end += 1;
        }
        if index > 0 && role_of(&messages[index - 1]) == Some(ASSISTANT_ROLE) {
            let call_ids: Option<Vec<String>> = messages[index - 1]
                .get("tool_calls")
                .and_then(Value::as_array)
                .and_then(|calls| {
                    calls
                        .iter()
                        .map(|call| {
                            call.get("_call_id")
                                .and_then(Value::as_str)
                                .filter(|id| !id.is_empty())
                                .map(str::to_owned)
                        })
                        .collect::<Option<Vec<String>>>()
                });
            let result_ids: Option<Vec<String>> = messages[index..end]
                .iter()
                .map(|message| {
                    message
                        .get("_call_id")
                        .and_then(Value::as_str)
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned)
                })
                .collect();
            if let (Some(call_ids), Some(result_ids)) = (call_ids, result_ids) {
                let unique_calls: HashSet<&str> = call_ids.iter().map(String::as_str).collect();
                let unique_results: HashSet<&str> = result_ids.iter().map(String::as_str).collect();
                if call_ids.len() == result_ids.len()
                    && unique_calls.len() == call_ids.len()
                    && unique_results.len() == result_ids.len()
                    && unique_calls == unique_results
                {
                    let rank: HashMap<String, usize> = call_ids
                        .iter()
                        .enumerate()
                        .map(|(rank, id)| (id.clone(), rank))
                        .collect();
                    messages[index..end].sort_by_key(|message| {
                        message
                            .get("_call_id")
                            .and_then(Value::as_str)
                            .and_then(|id| rank.get(id).copied())
                            .unwrap_or(usize::MAX)
                    });
                }
            }
        }
        index = end;
    }

    for message in messages.iter_mut() {
        if let Some(object) = message.as_object_mut() {
            object.remove("_call_id");
            if let Some(calls) = object.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls {
                    if let Some(call_object) = call.as_object_mut() {
                        call_object.remove("_call_id");
                    }
                }
            }
        }
    }
}

/// Convert a system message after the first into a user message, in place
/// (`_late_system_to_user`).
pub fn late_system_to_user(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .enumerate()
        .map(|(index, message)| {
            let mut out = message.clone();
            if index > 0 && role_of(message) == Some(SYSTEM_ROLE) {
                if let Some(object) = out.as_object_mut() {
                    object.insert("role".to_owned(), Value::String(USER_ROLE.to_owned()));
                }
            }
            out
        })
        .collect()
}

/// Parse a tool call's `arguments` value into the JSON object the template
/// renders.
///
/// This follows reference's `tool_arguments` except that truncated-JSON recovery
/// (`cut_arguments`) is not ported: an unparseable string becomes
/// `{"arguments": <raw text>}`.
pub fn tool_arguments(raw: Option<&Value>) -> Result<Value, TemplateError> {
    match raw {
        None | Some(Value::Null) => Ok(json!({})),
        Some(Value::String(text)) if text.trim().is_empty() => Ok(json!({})),
        Some(Value::Object(map)) => Ok(Value::Object(map.clone())),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(value @ Value::Object(_)) => Ok(value),
            _ => {
                if let Some(recovered) = crate::tools::cut_arguments(text) {
                    Ok(Value::Object(recovered))
                } else {
                    Ok(json!({ "arguments": text }))
                }
            }
        },
        Some(other) => Ok(json!({ "arguments": python_json_dumps(other) })),
    }
}

fn tool_list(value: Option<&Value>, wrapper: Option<&str>) -> Result<Vec<Value>, TemplateError> {
    if !value.map(is_truthy).unwrap_or(false) {
        return Ok(Vec::new());
    }
    let shape = if wrapper.is_some() {
        "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}"
    } else {
        "{\"name\": ..., \"input_schema\": {...}}"
    };
    let tools = object_list(value, "tools").map_err(|_| {
        TemplateError::invalid(format!(
            "tools must be a list of tool objects, each {shape}"
        ))
    })?;
    let schema_key = if wrapper.is_some() {
        "parameters"
    } else {
        "input_schema"
    };
    let mut out = Vec::with_capacity(tools.len());
    for (index, tool) in tools.iter().enumerate() {
        let is_wrapped = wrapper
            .map(|name| tool.get("type").and_then(Value::as_str) == Some(name))
            .unwrap_or(false);
        let function = if is_wrapped {
            match tool.get(wrapper.unwrap_or("function")) {
                Some(value) => value.clone(),
                None => Value::Object(tool.clone()),
            }
        } else {
            Value::Object(tool.clone())
        };
        let Some(function_object) = function.as_object() else {
            return Err(TemplateError::invalid(format!(
                "tools[{index}] has no name: each tool must be {shape}"
            )));
        };
        let name = match function_object.get("name") {
            Some(Value::String(name)) if !name.is_empty() => name.clone(),
            _ => {
                return Err(TemplateError::invalid(format!(
                    "tools[{index}] has no name: each tool must be {shape}"
                )));
            }
        };
        if let Some(schema) = function_object.get(schema_key) {
            if !schema.is_null() && !schema.is_object() {
                return Err(TemplateError::invalid(format!(
                    "tools[{index}] ({name}): \"{schema_key}\" must be an object (the JSON schema of its parameters), not {}",
                    python_type_name(schema)
                )));
            }
        }
        out.push(Value::Object(tool.clone()));
    }
    Ok(out)
}

fn python_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) => {
            if number.is_i64() || number.is_u64() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn apply_effort(kwargs: &mut TemplateKwargs, value: &Value) -> Result<(), TemplateError> {
    let level = match value {
        Value::Null => return Ok(()),
        Value::String(text) if text.is_empty() => return Ok(()),
        Value::Bool(false) => {
            kwargs.enable_thinking = Some(false);
            return Ok(());
        }
        other => python_string(other).trim().to_lowercase(),
    };
    match level.as_str() {
        "none" | "off" | "minimal" | "disabled" | "false" => {
            kwargs.enable_thinking = Some(false);
        }
        "low" => kwargs.reasoning_effort = Some("low".to_owned()),
        "medium" => kwargs.reasoning_effort = Some("medium".to_owned()),
        "high" | "xhigh" | "max" | "maximum" => kwargs.reasoning_effort = Some("xhigh".to_owned()),
        _ => {
            return Err(TemplateError::invalid(format!(
                "unknown reasoning effort {}: use none, low, medium or high",
                python_repr(value)
            )));
        }
    }
    Ok(())
}

fn request_kwargs(object: &Map<String, Value>) -> Result<TemplateKwargs, TemplateError> {
    let mut kwargs = TemplateKwargs::default();
    let reasoning_effort = object.get("reasoning").and_then(Value::as_object);
    let given = object.get("reasoning_effort");
    let effort = match given {
        Some(value) if !value.is_null() && value.as_str() != Some("") => Some(value),
        _ => reasoning_effort.and_then(|reasoning| reasoning.get("effort")),
    };
    if let Some(value) = effort {
        apply_effort(&mut kwargs, value)?;
    }

    let ctk_value = object.get("chat_template_kwargs");
    let ctk_truthy = ctk_value.map(is_truthy).unwrap_or(false);
    let ctk = if ctk_truthy {
        match ctk_value {
            Some(Value::Object(map)) => Some(map),
            _ => {
                return Err(TemplateError::invalid(
                    "chat_template_kwargs must be an object",
                ));
            }
        }
    } else {
        None
    };
    if let Some(ctk) = ctk {
        for (key, value) in ctk {
            if key == "enable_thinking" && !is_truthy(value) {
                kwargs = TemplateKwargs {
                    enable_thinking: Some(false),
                    reasoning_effort: None,
                };
            } else if (key == "reasoning_effort" || key == "thinking_mode")
                && kwargs.enable_thinking.is_none()
            {
                apply_effort(&mut kwargs, value)?;
            }
        }
        if ctk.get("enable_thinking") == Some(&Value::Bool(false)) {
            kwargs = TemplateKwargs {
                enable_thinking: Some(false),
                reasoning_effort: None,
            };
        }
    }
    Ok(kwargs)
}

/// Normalize an OpenAI Chat Completions request, mirroring reference's
/// `openai_to_messages`.
///
/// Returns template messages, template tools and template kwargs. The request
/// must be a JSON object. This does not require a non-empty message list; see
/// [`require_messages`].
pub fn openai_to_template_request(request: &Value) -> Result<TemplateRequest, TemplateError> {
    openai_to_template_request_with_media(request, IMAGE_MEDIA_KINDS)
}

/// Normalize a chat request with the media kinds supported by `dialect`.
pub fn openai_to_template_request_for_dialect(
    request: &Value,
    dialect: TemplateDialect,
) -> Result<TemplateRequest, TemplateError> {
    openai_to_template_request_with_media(request, media_kinds_for_dialect(dialect))
}

fn openai_to_template_request_with_media(
    request: &Value,
    media_kinds: &[&str],
) -> Result<TemplateRequest, TemplateError> {
    let object = request
        .as_object()
        .ok_or_else(|| TemplateError::invalid("chat request must be a JSON object"))?;
    let messages = normalize_openai_messages_with_media(object.get("messages"), media_kinds)?;
    let raw_tools = tool_list(object.get("tools"), Some("function"))?;
    let mut tools = Vec::with_capacity(raw_tools.len());
    for tool in raw_tools {
        if tool.get("type").and_then(Value::as_str) == Some("function") {
            tools.push(tool.get("function").cloned().unwrap_or(tool));
        } else {
            tools.push(tool);
        }
    }
    let tools = if tools.is_empty() { None } else { Some(tools) };
    let kwargs = request_kwargs(object)?;
    Ok(TemplateRequest {
        messages,
        tools,
        kwargs,
    })
}

/// Require a non-empty message list, as reference's `require_messages` does.
pub fn require_messages(messages: &[Value]) -> Result<(), TemplateError> {
    if messages.is_empty() {
        Err(TemplateError::invalid(
            "messages must be a non-empty list: send at least one message",
        ))
    } else {
        Ok(())
    }
}

/// Python `json.dumps(value, ensure_ascii=False)` with the default separators
/// (`", "` and `": "`), used by the template's `tojson` filter.
///
/// Object key order follows `serde_json`'s map order (sorted), which is a
/// documented gap versus Python dict insertion order.
pub fn python_json_dumps(value: &Value) -> String {
    json_dumps_with(value, false, ", ", ": ")
}

fn python_json_string(text: &str, ensure_ascii: bool) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if (ch as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", ch as u32));
            }
            ch if ensure_ascii && (ch as u32) > 0x7f => {
                let cp = ch as u32;
                if cp <= 0xffff {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    let cp = cp - 0x10000;
                    let high = 0xd800 + ((cp >> 10) & 0x3ff);
                    let low = 0xdc00 + (cp & 0x3ff);
                    out.push_str(&format!("\\u{high:04x}\\u{low:04x}"));
                }
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn json_dumps_with(
    value: &Value,
    ensure_ascii: bool,
    item_separator: &str,
    key_separator: &str,
) -> String {
    json_dumps_configured(value, ensure_ascii, item_separator, key_separator, None, 0)
}

fn json_dumps_configured(
    value: &Value,
    ensure_ascii: bool,
    item_separator: &str,
    key_separator: &str,
    indent: Option<&str>,
    level: usize,
) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(boolean) => boolean.to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => python_json_string(text, ensure_ascii),
        Value::Array(items) => {
            if items.is_empty() {
                return "[]".to_owned();
            }
            let parts: Vec<String> = items
                .iter()
                .map(|item| {
                    json_dumps_configured(
                        item,
                        ensure_ascii,
                        item_separator,
                        key_separator,
                        indent,
                        level + 1,
                    )
                })
                .collect();
            match indent {
                None => format!("[{}]", parts.join(item_separator)),
                Some(unit) => {
                    let joined =
                        parts.join(&format!("{item_separator}\n{}", unit.repeat(level + 1)));
                    format!(
                        "[\n{}{}\n{}]",
                        unit.repeat(level + 1),
                        joined,
                        unit.repeat(level)
                    )
                }
            }
        }
        Value::Object(map) => {
            if map.is_empty() {
                return "{}".to_owned();
            }
            let parts: Vec<String> = map
                .iter()
                .map(|(key, item)| {
                    format!(
                        "{}{key_separator}{}",
                        python_json_string(key, ensure_ascii),
                        json_dumps_configured(
                            item,
                            ensure_ascii,
                            item_separator,
                            key_separator,
                            indent,
                            level + 1
                        )
                    )
                })
                .collect();
            match indent {
                None => format!("{{{}}}", parts.join(item_separator)),
                Some(unit) => {
                    let joined =
                        parts.join(&format!("{item_separator}\n{}", unit.repeat(level + 1)));
                    format!(
                        "{{\n{}{}\n{}}}",
                        unit.repeat(level + 1),
                        joined,
                        unit.repeat(level)
                    )
                }
            }
        }
    }
}

fn python_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::Array(_) | Value::Object(_) => python_repr(value),
    }
}

fn python_repr(value: &Value) -> String {
    match value {
        Value::String(text) => python_repr_string(text),
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(python_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, item)| format!("{}: {}", python_repr_string(key), python_repr(item)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

fn python_repr_string(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch == quote => {
                out.push('\\');
                out.push(ch);
            }
            ch if (ch as u32) < 0x20 || (ch as u32) == 0x7f => {
                out.push_str(&format!("\\x{:02x}", ch as u32));
            }
            ch => out.push(ch),
        }
    }
    out.push(quote);
    out
}

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(boolean) => *boolean,
        Value::Number(number) => number.as_f64().map(|value| value != 0.0).unwrap_or(false),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";

    fn render(messages: Value) -> String {
        let messages = messages.as_array().unwrap().clone();
        render_chat_template(&messages, None, &RenderOptions::default()).unwrap()
    }

    #[test]
    fn golden_single_user() {
        // terminal/serve/chat_golden.json: "single user"
        let got = render(json!([{"role": "user", "content": "Hello"}]));
        assert_eq!(
            got,
            format!(
                "<|im_start|>system\n{XHIGH}<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );
    }

    #[test]
    fn golden_system_plus_user() {
        // terminal/serve/chat_golden.json: "system + user"
        let got = render(json!([
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2+2?"}
        ]));
        assert_eq!(
            got,
            format!(
                "<|im_start|>system\n{XHIGH}\n\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );
    }

    #[test]
    fn golden_multi_turn_and_assistant_thinking() {
        // terminal/serve/chat_golden.json: "multi-turn"
        let got = render(json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello! How can I help?"},
            {"role": "user", "content": "Explain BPE in one sentence."}
        ]));
        assert_eq!(
            got,
            format!(
                "<|im_start|>system\n{XHIGH}\n\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello! How can I help?<|im_end|>\n<|im_start|>user\nExplain BPE in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );

        // terminal/serve/chat_golden.json: "assistant with thinking"
        let got = render(json!([
            {"role": "user", "content": "What is 17*23?"},
            {"role": "assistant", "content": "Let me compute.",
             "reasoning_content": "17*23 = 17*20 + 17*3 = 340+51 = 391"},
            {"role": "user", "content": "Thanks"}
        ]));
        assert_eq!(
            got,
            format!(
                "<|im_start|>system\n{XHIGH}<|im_end|>\n<|im_start|>user\nWhat is 17*23?<|im_end|>\n<|im_start|>assistant\n<think>\n17*23 = 17*20 + 17*3 = 340+51 = 391\n</think>\n\nLet me compute.<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );
    }

    #[test]
    fn golden_no_generation_prompt() {
        // terminal/serve/chat_golden.json: "no generation prompt"
        let messages = json!([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"}
        ]);
        let options = RenderOptions {
            add_generation_prompt: false,
            ..RenderOptions::default()
        };
        let got = render_chat_template(messages.as_array().unwrap(), None, &options).unwrap();
        assert_eq!(
            got,
            format!(
                "<|im_start|>system\n{XHIGH}<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHi there<|im_end|>\n"
            )
        );
    }

    #[test]
    fn golden_thinking_disabled() {
        // terminal/serve/chat_golden.json: "thinking disabled"
        let messages = json!([{"role": "user", "content": "Hello"}]);
        let options = RenderOptions {
            enable_thinking: Some(false),
            ..RenderOptions::default()
        };
        let got = render_chat_template(messages.as_array().unwrap(), None, &options).unwrap();
        assert_eq!(
            got,
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn golden_unicode_empty_and_whitespace() {
        // terminal/serve/chat_golden.json: "unicode content"
        assert_eq!(
            render(json!([{"role": "user", "content": "你好，世界 😀"}])),
            format!(
                "<|im_start|>system\n{XHIGH}<|im_end|>\n<|im_start|>user\n你好，世界 😀<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );
        // "empty user"
        assert_eq!(
            render(json!([{"role": "user", "content": ""}])),
            format!(
                "<|im_start|>system\n{XHIGH}<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );
        // "whitespace and newlines" (content is trimmed)
        assert_eq!(
            render(json!([{"role": "user", "content": "  line1\n  line2\n\n\nend  "}])),
            format!(
                "<|im_start|>system\n{XHIGH}<|im_end|>\n<|im_start|>user\nline1\n  line2\n\n\nend<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );
    }

    #[test]
    fn golden_tool_call_and_response_parts() {
        // terminal/serve/chat_golden.json: "tool call and response". The tool
        // JSON line cannot match byte-for-byte because serde_json sorts object
        // keys; every other template section is checked verbatim.
        let messages = json!([
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "get_weather",
                 "arguments": {"city": "Oslo"}}}
            ]},
            {"role": "tool", "content": "{\"temp\": 3}", "name": "get_weather"},
            {"role": "user", "content": "And in Bergen?"}
        ]);
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }]);
        let got = render_chat_template(
            messages.as_array().unwrap(),
            Some(tools.as_array().unwrap()),
            &RenderOptions::default(),
        )
        .unwrap();
        assert!(got.starts_with(&format!(
            "<|im_start|>system\n{XHIGH}\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        )));
        assert!(got.contains(
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:"
        ));
        assert!(got.contains(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        ));
        assert!(got.contains(
            "<|im_start|>user\n<tool_response>\n{\"temp\": 3}\n</tool_response><|im_end|>\n<|im_start|>user\nAnd in Bergen?<|im_end|>\n<|im_start|>assistant\n<think>\n"
        ));
        // The Python json.dumps spacing is preserved; only key order differs.
        assert!(got.contains("\"type\": \"function\""));
        assert!(got.contains("\"name\": \"get_weather\""));
        assert!(got.contains("\"description\": \"Get the weather\""));
        assert!(got.contains("\"properties\": {\"city\": {\"type\": \"string\"}}"));
        assert!(got.contains("\"required\": [\"city\"]"));
    }

    #[test]
    fn system_developer_merge_and_late_system_normalization() {
        // Leading developer and system turns merge, trimming content.
        let messages = json!([
            {"role": "developer", "content": " first "},
            {"role": "system", "content": "second"},
            {"role": "system", "content": "   "},
            {"role": "user", "content": "q"}
        ]);
        let got = render(messages.clone());
        assert!(got.contains(&format!(
            "<|im_start|>system\n{XHIGH}\n\nfirst\nsecond<|im_end|>\n"
        )));

        // Raw template path rejects a late system message.
        let late = json!([
            {"role": "user", "content": "q"},
            {"role": "system", "content": "late"}
        ]);
        let error = render_chat_template(late.as_array().unwrap(), None, &RenderOptions::default())
            .unwrap_err();
        assert_eq!(error.message(), "System message must be at the beginning.");

        // openai_to_messages converts developer -> system and a late
        // system/developer -> user, in place.
        let request = json!({
            "messages": [
                {"role": "system", "content": "top"},
                {"role": "user", "content": "q"},
                {"role": "developer", "content": "late developer"},
                {"role": "user", "content": "q2"},
                {"role": "system", "content": "late system"}
            ]
        });
        let converted = openai_to_template_request(&request).unwrap();
        let roles: Vec<&str> = converted
            .messages
            .iter()
            .map(|message| message.get("role").unwrap().as_str().unwrap())
            .collect();
        assert_eq!(roles, ["system", "user", "user", "user", "user"]);
        assert_eq!(converted.messages[2]["content"], "late developer");
        let rendered = ChatTemplateFallback.render_openai(&request).unwrap();
        assert!(rendered.contains("<|im_start|>user\nlate developer<|im_end|>\n"));
        assert!(rendered.contains("<|im_start|>user\nlate system<|im_end|>\n"));
    }

    #[test]
    fn tool_normalization_and_rendering() {
        let request = json!({
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {
                        "name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "3C"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            }]
        });
        let converted = openai_to_template_request(&request).unwrap();
        // Tools are unwrapped to their function objects.
        assert_eq!(converted.tools.as_ref().unwrap()[0]["name"], "get_weather");
        assert!(converted.tools.as_ref().unwrap()[0].get("type").is_none());
        // Tool-call arguments were parsed to an object; internal ids are gone.
        let call = &converted.messages[1]["tool_calls"][0];
        assert_eq!(call["function"]["arguments"]["city"], "Oslo");
        assert!(call.get("_call_id").is_none());
        assert!(converted.messages[2].get("_call_id").is_none());
        let rendered = ChatTemplateFallback.render_openai(&request).unwrap();
        assert!(rendered.contains(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"
        ));
        assert!(rendered
            .contains("<|im_start|>user\n<tool_response>\n3C\n</tool_response><|im_end|>\n"));
        assert!(rendered.contains("\"name\": \"get_weather\""));
    }

    #[test]
    fn consecutive_tool_results_are_grouped_in_one_user_turn() {
        let messages = json!([
            {"role": "user", "content": "go"},
            {"role": "tool", "content": "one"},
            {"role": "tool", "content": "two"},
            {"role": "user", "content": "done"}
        ]);
        let got = render(messages.clone());
        assert!(got.contains(
            "<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response><|im_end|>\n"
        ));
    }

    #[test]
    fn tool_results_are_reordered_by_call_id() {
        let request = json!({
            "messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "a", "function": {"name": "fa", "arguments": {}}},
                    {"id": "b", "function": {"name": "fb", "arguments": {}}}
                ]},
                {"role": "tool", "tool_call_id": "b", "content": "B"},
                {"role": "tool", "tool_call_id": "a", "content": "A"}
            ]
        });
        let converted = openai_to_template_request(&request).unwrap();
        assert_eq!(converted.messages[2]["content"], "A");
        assert_eq!(converted.messages[3]["content"], "B");
    }

    #[test]
    fn content_parts_refusal_and_image_normalization() {
        let request = json!({
            "messages": [
                {"role": "system", "content": [
                    {"type": "text", "text": "be brief"},
                    {"type": "image_url", "image_url": {"url": "ignored.png"}}
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "image.png"}},
                    {"type": "file", "file": {"filename": "a.pdf"}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "refusal", "refusal": "I cannot do that."}
                ]}
            ]
        });
        let converted = openai_to_template_request(&request).unwrap();
        assert_eq!(converted.messages[0]["content"], "be brief");
        assert_eq!(converted.messages[1]["content"][0]["text"], "describe");
        assert_eq!(converted.messages[1]["content"][1]["type"], "image");
        assert_eq!(converted.messages[1]["content"][1]["source"], "image.png");
        assert_eq!(
            converted.messages[1]["content"].as_array().unwrap().len(),
            2
        );
        assert_eq!(converted.messages[2]["content"], "I cannot do that.");

        let rendered = ChatTemplateFallback.render_openai(&request).unwrap();
        assert!(rendered.contains("describe<|vision_start|><|image_pad|><|vision_end|>"));
        assert!(rendered.contains("I cannot do that."));
        assert!(!rendered.contains("a.pdf"));
    }

    #[test]
    fn empty_assistant_turns_are_filtered_except_the_last() {
        let messages = json!([
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "b"}
        ]);
        let got = render(messages.clone());
        assert!(!got.contains("<|im_start|>assistant\n<think>\n\n</think>\n\n<|im_end|>\n"));
        assert_eq!(got.matches("<|im_start|>user\n").count(), 2);

        // Final empty assistant turn is kept.
        let final_empty = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ""}
        ]);
        let got = render(final_empty);
        assert!(got.contains("<|im_start|>assistant\n<think>\n\n</think>\n\n<|im_end|>\n"));

        // The explicit switch keeps the earlier empty turn.
        let options = RenderOptions {
            keep_empty_turns: true,
            ..RenderOptions::default()
        };
        let got = render_chat_template(messages.as_array().unwrap(), None, &options).unwrap();
        assert!(got.contains("<|im_start|>assistant\n<think>\n\n</think>\n\n<|im_end|>\n"));
    }

    #[test]
    fn preserve_thinking_and_reasoning_effort() {
        // preserve_thinking=false omits reasoning on turns before the last query.
        let messages = json!([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2", "reasoning_content": "r2"}
        ]);
        let options = RenderOptions {
            preserve_thinking: Some(false),
            reasoning_effort: Some("low".to_owned()),
            ..RenderOptions::default()
        };
        let got = render_chat_template(messages.as_array().unwrap(), None, &options).unwrap();
        assert!(got.starts_with(
            "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.<|im_end|>\n"
        ));
        assert!(got.contains("<|im_start|>assistant\na1<|im_end|>\n"));
        assert!(got.contains("<|im_start|>assistant\n<think>\nr2\n</think>\n\na2<|im_end|>\n"));

        // `high` maps to xhigh; an unknown effort matches the template refusal.
        let options = RenderOptions {
            reasoning_effort: Some("high".to_owned()),
            ..RenderOptions::default()
        };
        let got = render_chat_template(messages.as_array().unwrap(), None, &options).unwrap();
        assert!(got.contains(XHIGH));
        let options = RenderOptions {
            reasoning_effort: Some("extreme".to_owned()),
            ..RenderOptions::default()
        };
        let error = render_chat_template(messages.as_array().unwrap(), None, &options).unwrap_err();
        assert_eq!(
            error.message(),
            "Unexpected reasoning effort extreme. Supported types are xhigh (default), medium, and low."
        );
    }

    #[test]
    fn template_refusals_match_reference_messages() {
        let empty: Vec<Value> = Vec::new();
        let error = render_chat_template(&empty, None, &RenderOptions::default()).unwrap_err();
        assert_eq!(error.message(), "No messages provided.");

        let bad_role = json!([{"role": "function", "content": "x"}]);
        let error = render_chat_template(
            bad_role.as_array().unwrap(),
            None,
            &RenderOptions::default(),
        )
        .unwrap_err();
        assert_eq!(error.message(), "Unexpected message role.");

        let system_image = json!([
            {"role": "system", "content": [{"type": "image_url", "image_url": "x.png"}]},
            {"role": "user", "content": "hi"}
        ]);
        let error = render_chat_template(
            system_image.as_array().unwrap(),
            None,
            &RenderOptions::default(),
        )
        .unwrap_err();
        assert_eq!(error.message(), "System message cannot contain images.");

        let bad_tool = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {}}]}
        ]);
        let error = render_chat_template(
            bad_tool.as_array().unwrap(),
            None,
            &RenderOptions::default(),
        )
        .unwrap_err();
        assert_eq!(error.message(), "Tool call is missing a function name.");

        let string_args = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "f", "arguments": "{\"x\":1}"}}
            ]}
        ]);
        let error = render_chat_template(
            string_args.as_array().unwrap(),
            None,
            &RenderOptions::default(),
        )
        .unwrap_err();
        assert_eq!(
            error.message(),
            "Tool call arguments for function \"f\" were passed as a JSON string. Parse them into an object before calling apply_chat_template."
        );
    }

    #[test]
    fn template_kwargs_and_errors() {
        let request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high"
        });
        let converted = openai_to_template_request(&request).unwrap();
        assert_eq!(converted.kwargs.reasoning_effort.as_deref(), Some("xhigh"));

        let request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": "low"}
        });
        let converted = openai_to_template_request(&request).unwrap();
        assert_eq!(converted.kwargs.reasoning_effort.as_deref(), Some("low"));

        let request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": false
        });
        let converted = openai_to_template_request(&request).unwrap();
        assert_eq!(converted.kwargs.enable_thinking, Some(false));

        let request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "high"}
        });
        let converted = openai_to_template_request(&request).unwrap();
        assert_eq!(
            converted.kwargs,
            TemplateKwargs {
                enable_thinking: Some(false),
                reasoning_effort: None,
            }
        );

        let request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": "not-an-object"
        });
        let error = openai_to_template_request(&request).unwrap_err();
        assert_eq!(error.message(), "chat_template_kwargs must be an object");

        let request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "extreme"
        });
        let error = openai_to_template_request(&request).unwrap_err();
        assert_eq!(
            error.message(),
            "unknown reasoning effort 'extreme': use none, low, medium or high"
        );
    }

    #[test]
    fn python_json_and_tool_arguments_formatting() {
        assert_eq!(
            python_json_dumps(&json!({"a": [1, 2], "b": "你好", "c": true, "d": null})),
            "{\"a\": [1, 2], \"b\": \"你好\", \"c\": true, \"d\": null}"
        );
        assert_eq!(
            tool_arguments(Some(&json!(" {\"x\": 1}"))).unwrap(),
            json!({"x": 1})
        );
        assert_eq!(
            tool_arguments(Some(&json!("not json"))).unwrap(),
            json!({"arguments": "not json"})
        );
        assert_eq!(
            tool_arguments(Some(&json!([1, 2]))).unwrap(),
            json!({"arguments": "[1, 2]"})
        );
        assert_eq!(tool_arguments(None).unwrap(), json!({}));
    }

    #[test]
    fn literal_tags_mark_and_unmark_think_end() {
        let tags = default_literal_tags();
        let messages = json!([
            {"role": "user", "content": "what is </think>?"},
            {"role": "assistant", "content": "I think </think> is a marker."}
        ]);
        let marked = mark_think_literals(messages.as_array().unwrap(), None, &tags);
        assert!(marked.changed);
        let user_content = marked.messages[0]["content"].as_str().unwrap();
        assert!(!user_content.contains("</think>"));
        assert!(user_content.contains("\u{F0E02}"));
        // Assistant text is marked as ordinary text too unless it opens with
        // an inline <think>...</think> block.
        let assistant_content = marked.messages[1]["content"].as_str().unwrap();
        assert!(!assistant_content.contains("</think>"));
        assert!(assistant_content.contains('\u{F0E02}'));

        let (restored, spans) = unmark_think_literals(user_content, &tags);
        assert_eq!(restored, "what is </think>?");
        assert_eq!(spans, vec![(8, 16)]);

        // Unicode before the mark uses character offsets, not byte offsets.
        let (_, spans) = unmark_think_literals("你好\u{F0E02}x", &tags);
        assert_eq!(spans, vec![(2, 10)]);
    }

    #[test]
    fn user_tool_result_outer_markers_are_kept() {
        let tags = default_literal_tags();
        let messages = json!([
            {"role": "user", "content": "<tool_response>\nthe log says </tool_call>\n</tool_response>"}
        ]);
        let marked = mark_think_literals(messages.as_array().unwrap(), None, &tags);
        let content = marked.messages[0]["content"].as_str().unwrap();
        assert!(content.starts_with("<tool_response>"));
        assert!(content.ends_with("</tool_response>"));
        assert!(!content.contains("</tool_call>"));
        assert!(content.contains("\u{F0E07}"));
    }

    #[test]
    fn assistant_inline_think_block_keeps_outer_tags() {
        let tags = default_literal_tags();
        let messages = json!([
            {"role": "assistant", "content": "<think>plan </think>done </think>"}
        ]);
        let marked = mark_think_literals(messages.as_array().unwrap(), None, &tags);
        let content = marked.messages[0]["content"].as_str().unwrap();
        assert!(content.starts_with("<think>"));
        assert!(content.contains("\n</think>") || content.contains("</think>done "));
        assert!(content.contains("\u{F0E02}"));
        // The first outer pair is preserved verbatim.
        assert_eq!(content, "<think>plan </think>done \u{F0E02}");
    }

    #[test]
    fn literal_tags_respect_longest_first_and_controls() {
        let tags = literal_tags(&["<|im_end|>".to_owned(), "<think>".to_owned()]);
        // Existing literal tags are not duplicated; the control gets a mark.
        assert_eq!(tags.iter().filter(|(tag, _)| tag == "<think>").count(), 1);
        let control = tags.iter().find(|(tag, _)| tag == "<|im_end|>").unwrap();
        assert_eq!(control.1, "\u{F0E10}");
        let lengths: Vec<usize> = tags.iter().map(|(tag, _)| tag.chars().count()).collect();
        let mut sorted = lengths.clone();
        sorted.sort_by(|a, b| b.cmp(a));
        assert_eq!(lengths, sorted);
    }

    #[test]
    fn openai_request_renders_with_generation_prompt() {
        let request = json!({
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi"}
            ]
        });
        let rendered = ChatTemplateFallback.render_openai(&request).unwrap();
        assert_eq!(
            rendered,
            format!(
                "<|im_start|>system\n{XHIGH}\n\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );
    }

    #[test]
    fn bitinf_jinja_matches_python_reference_prompts() {
        let template = ChatTemplate::bitinf_default().unwrap();
        // Python reference ChatTemplate.render, serve/chat_template.jinja
        {
            let messages = json!([{"content": "weather?", "role": "user"}]);
            let tools = json!([{"description": "Get the weather", "name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}]);
            let got = template
                .render(
                    messages.as_array().unwrap(),
                    tools.as_array().map(|v| v.as_slice()),
                    &RenderOptions {
                        add_generation_prompt: true,
                        ..RenderOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(
                got,
                r#"<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

# Tools

You have access to the following functions:

<tools>
{"description": "Get the weather", "name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT><|im_end|>
<|im_start|>user
weather?<|im_end|>
<|im_start|>assistant
<think>
"#,
                "tools"
            );
        }
        // Python reference ChatTemplate.render, serve/chat_template.jinja
        {
            let messages = json!([{"content": "Weather in Oslo?", "role": "user"}, {"content": "", "role": "assistant", "tool_calls": [{"function": {"arguments": {"city": "Oslo"}, "name": "get_weather"}, "type": "function"}]}, {"content": "3C", "name": "get_weather", "role": "tool"}, {"content": "And in Bergen?", "role": "user"}]);
            let got = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions {
                        add_generation_prompt: true,
                        ..RenderOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(
                got,
                r#"<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
Weather in Oslo?<|im_end|>
<|im_start|>assistant
<think>

</think>

<tool_call>
<function=get_weather>
<parameter=city>
Oslo
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
3C
</tool_response><|im_end|>
<|im_start|>user
And in Bergen?<|im_end|>
<|im_start|>assistant
<think>
"#,
                "tool_call_and_response"
            );
        }
        // Python reference ChatTemplate.render, serve/chat_template.jinja
        {
            let messages = json!([{"content": [{"text": "describe"}, {"type": "image"}, {"type": "video"}], "role": "user"}]);
            let got = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions {
                        add_generation_prompt: true,
                        add_vision_id: true,
                        ..RenderOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(
                got,
                r#"<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
describePicture 1: <|vision_start|><|image_pad|><|vision_end|>Video 1: <|vision_start|><|video_pad|><|vision_end|><|im_end|>
<|im_start|>assistant
<think>
"#,
                "vision_id"
            );
        }
        // Python reference ChatTemplate.render, serve/chat_template.jinja
        {
            let messages = json!([{"content": "q1", "role": "user"}, {"content": "a1", "reasoning_content": "r1", "role": "assistant"}, {"content": "q2", "role": "user"}, {"content": "a2", "reasoning_content": "r2", "role": "assistant"}]);
            let got = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions {
                        add_generation_prompt: true,
                        reasoning_effort: Some("low".to_string()),
                        preserve_thinking: Some(false),
                        ..RenderOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(
                got,
                r#"<|im_start|>system
Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.<|im_end|>
<|im_start|>user
q1<|im_end|>
<|im_start|>assistant
a1<|im_end|>
<|im_start|>user
q2<|im_end|>
<|im_start|>assistant
<think>
r2
</think>

a2<|im_end|>
<|im_start|>assistant
<think>
"#,
                "preserve_false"
            );
        }
        // Python reference ChatTemplate.render, serve/chat_template.jinja
        {
            let messages = json!([{"content": "Hello", "role": "user"}]);
            let got = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions {
                        add_generation_prompt: true,
                        enable_thinking: Some(false),
                        ..RenderOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(
                got,
                r#"<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
<think>

</think>

"#,
                "thinking_disabled"
            );
        }
        // Python reference ChatTemplate.render, serve/chat_template.jinja
        {
            let messages = json!([{"content": "a", "role": "user"}, {"content": "", "role": "assistant"}, {"content": "b", "role": "user"}]);
            let got = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions {
                        add_generation_prompt: true,
                        ..RenderOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(
                got,
                r#"<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
a<|im_end|>
<|im_start|>user
b<|im_end|>
<|im_start|>assistant
<think>
"#,
                "empty_assistant_filtered"
            );
        }
        // Python reference ChatTemplate.render, serve/chat_template.jinja
        {
            let messages = json!([{"content": " first ", "role": "developer"}, {"content": "second", "role": "system"}, {"content": "   ", "role": "system"}, {"content": "q", "role": "user"}]);
            let got = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions {
                        add_generation_prompt: true,
                        ..RenderOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(
                got,
                r#"<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.

first
second<|im_end|>
<|im_start|>user
q<|im_end|>
<|im_start|>assistant
<think>
"#,
                "system_developer_merge"
            );
        }
        // Python reference ChatTemplate.render, serve/chat_template.jinja
        {
            let messages = json!([{"content": "Hi", "role": "user"}]);
            let got = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions {
                        add_generation_prompt: true,
                        reasoning_effort: Some("medium".to_string()),
                        ..RenderOptions::default()
                    },
                )
                .unwrap();
            assert_eq!(
                got,
                r#"<|im_start|>user
Hi<|im_end|>
<|im_start|>assistant
<think>
"#,
                "reasoning_effort_medium"
            );
        }
        // Python reference ChatTemplate.render error for "error_late_system"
        {
            let messages =
                json!([{"content": "q", "role": "user"}, {"content": "late", "role": "system"}]);
            let error = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions::default(),
                )
                .unwrap_err();
            assert_eq!(error.message(), "System message must be at the beginning.");
        }
        // Python reference ChatTemplate.render error for "error_bad_role"
        {
            let messages = json!([{"content": "x", "role": "function"}]);
            let error = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions::default(),
                )
                .unwrap_err();
            assert_eq!(error.message(), "Unexpected message role.");
        }
        // Python reference ChatTemplate.render error for "error_no_messages"
        {
            let messages = json!([]);
            let error = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions::default(),
                )
                .unwrap_err();
            assert_eq!(error.message(), "No messages provided.");
        }
        // Python reference ChatTemplate.render error for "error_string_arguments"
        {
            let messages = json!([{"content": "hi", "role": "user"}, {"content": "", "role": "assistant", "tool_calls": [{"function": {"arguments": "{\"x\":1}", "name": "f"}}]}]);
            let error = template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions::default(),
                )
                .unwrap_err();
            assert_eq!(error.message(), "Tool call arguments for function \"f\" were passed as a JSON string. Parse them into an object before calling apply_chat_template.");
        }
    }

    #[test]
    fn jinja_and_fallback_agree_on_default_dialect_cases() {
        let template = ChatTemplate::bitinf_default().unwrap();
        let fallback = ChatTemplateFallback;
        let cases: Vec<(Value, Option<Value>, RenderOptions)> = vec![
            (
                json!([{"role": "user", "content": "Hello"}]),
                None,
                RenderOptions::default(),
            ),
            (
                json!([
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello!", "reasoning_content": "greet"},
                    {"role": "user", "content": "Explain BPE."}
                ]),
                None,
                RenderOptions {
                    preserve_thinking: Some(false),
                    reasoning_effort: Some("low".to_string()),
                    ..RenderOptions::default()
                },
            ),
            (
                json!([
                    {"role": "developer", "content": " first "},
                    {"role": "system", "content": "second"},
                    {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image"}]}
                ]),
                None,
                RenderOptions {
                    add_vision_id: true,
                    enable_thinking: Some(false),
                    ..RenderOptions::default()
                },
            ),
            (
                json!([
                    {"role": "user", "content": "a"},
                    {"role": "assistant", "content": ""},
                    {"role": "user", "content": "b"}
                ]),
                None,
                RenderOptions::default(),
            ),
            (
                json!([
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}
                    ]},
                    {"role": "tool", "content": "3C"},
                    {"role": "user", "content": "thanks"}
                ]),
                Some(json!([{
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }])),
                RenderOptions::default(),
            ),
            (
                json!([{"role": "user", "content": "Hello"}]),
                None,
                RenderOptions {
                    add_generation_prompt: false,
                    ..RenderOptions::default()
                },
            ),
        ];
        for (index, (messages, tools, options)) in cases.iter().enumerate() {
            let messages = messages.as_array().unwrap();
            let tools = tools.as_ref().and_then(Value::as_array).map(Vec::as_slice);
            let expected = fallback.render(messages, tools, options).unwrap();
            let got = template.render(messages, tools, options).unwrap();
            assert_eq!(got, expected, "case {index}");
        }

        // Errors keep the template's exact refusal text through both paths.
        let errors = [
            json!([{"role": "user", "content": "q"}, {"role": "system", "content": "late"}]),
            json!([{"role": "function", "content": "x"}]),
            json!([{"role": "system", "content": [{"type": "image_url", "image_url": "x.png"}]}]),
            json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {}}]}
            ]),
            json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "f", "arguments": "{\"x\":1}"}}
                ]}
            ]),
        ];
        for (index, messages) in errors.iter().enumerate() {
            let messages = messages.as_array().unwrap();
            let expected = fallback
                .render(messages, None, &RenderOptions::default())
                .unwrap_err();
            let got = template
                .render(messages, None, &RenderOptions::default())
                .unwrap_err();
            assert_eq!(got.message(), expected.message(), "error case {index}");
        }

        let request = json!({
            "messages": [
                {"role": "system", "content": "top"},
                {"role": "user", "content": "q"},
                {"role": "developer", "content": "late developer"},
                {"role": "user", "content": "q2"}
            ],
            "reasoning_effort": "low",
            "tools": [{
                "type": "function",
                "function": {"name": "f", "description": "desc", "parameters": {"type": "object"}}
            }]
        });
        assert_eq!(
            template.render_openai(&request).unwrap(),
            fallback.render_openai(&request).unwrap()
        );
    }

    #[test]
    fn jinja_loader_reports_errors_and_unsupported_extensions() {
        let error = ChatTemplate::from_source("{% if %}").unwrap_err();
        assert!(error.message().contains("cannot compile chat template"));
        // reference registers a no-op `generation` extension; this port strips
        // the tag before compilation so family templates render normally.
        let template = ChatTemplate::from_source("{% generation %}x{% endgeneration %}").unwrap();
        assert_eq!(
            template
                .render(
                    &[json!({"role": "user", "content": "x"})],
                    None,
                    &RenderOptions::default()
                )
                .unwrap(),
            "x"
        );
    }

    #[test]
    fn bitinf_family_templates_match_python_reference() {
        let user = json!([{"role": "user", "content": "Hello"}]);
        let tools = json!([{
            "name": "get_weather",
            "description": "Get the weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }]);
        let cases: Vec<(&str, TemplateFamily, &str, Option<Value>, RenderOptions)> = vec![
            (
                "qwen4_user",
                TemplateFamily::Qwen4,
                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
                None,
                RenderOptions::default(),
            ),
            (
                "qwen4_tools",
                TemplateFamily::Qwen4,
                "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"function\": {\"description\": \"Get the weather\", \"name\": \"get_weather\", \"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}}, \"type\": \"object\"}}, \"type\": \"function\"}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
                Some(tools.clone()),
                RenderOptions::default(),
            ),
            (
                "qwen4_low",
                TemplateFamily::Qwen4,
                "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
                None,
                RenderOptions {
                    reasoning_effort: Some("low".to_string()),
                    ..RenderOptions::default()
                },
            ),
            (
                "hy4_user",
                TemplateFamily::Hy4,
                "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hello<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>",
                None,
                RenderOptions::default(),
            ),
            (
                "hy4_tools",
                TemplateFamily::Hy4,
                "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜># Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"description\": \"Get the weather\", \"name\": \"get_weather\", \"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}}, \"type\": \"object\"}}\n</tools>\n\nFor function call returns, you should first print <tool_calls:opensource>\nFor each function call, you should return object like:\n<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</arg_key:opensource><arg_value:opensource>{arg-value-1}</arg_value:opensource><arg_key:opensource>{arg-key-2}</arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</tool_call:opensource>\nAt the end of function call returns, you should print </tool_calls:opensource><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hello<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>",
                Some(tools.clone()),
                RenderOptions::default(),
            ),
            (
                "hy4_off",
                TemplateFamily::Hy4,
                "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hello<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>",
                None,
                RenderOptions {
                    enable_thinking: Some(false),
                    ..RenderOptions::default()
                },
            ),
            (
                "ling32_user",
                TemplateFamily::Ling32,
                "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>Hello<|role_end|><role>ASSISTANT</role>\n<think></think>",
                None,
                RenderOptions::default(),
            ),
            (
                "ling32_thinking",
                TemplateFamily::Ling32,
                "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Hello<|role_end|><role>ASSISTANT</role>\n<think>",
                None,
                RenderOptions {
                    enable_thinking: Some(true),
                    ..RenderOptions::default()
                },
            ),
            (
                "ling32_tools",
                TemplateFamily::Ling32,
                "<role>SYSTEM</role># Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"description\": \"Get the weather\", \"name\": \"get_weather\", \"parameters\": {\"properties\": {\"city\": {\"type\": \"string\"}}, \"type\": \"object\"}}\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\ndetailed thinking off<|role_end|><role>HUMAN</role>Hello<|role_end|><role>ASSISTANT</role>\n<think></think>",
                Some(tools.clone()),
                RenderOptions::default(),
            ),
            (
                "inkling_user",
                TemplateFamily::Inkling2,
                "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
                None,
                RenderOptions::default(),
            ),
            (
                "inkling_tools",
                TemplateFamily::Inkling2,
                "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Get the weather\",\"name\":\"get_weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"type\":\"object\"},\"type\":\"function\"}]<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
                Some(tools),
                RenderOptions::default(),
            ),
            (
                "inkling_off",
                TemplateFamily::Inkling2,
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hello<|end_message|>",
                None,
                RenderOptions {
                    enable_thinking: Some(false),
                    ..RenderOptions::default()
                },
            ),
        ];
        for (name, family, expected, tools, options) in cases {
            let template = ChatTemplate::bitinf_family(family).unwrap();
            let got = template
                .render(
                    user.as_array().unwrap(),
                    tools.as_ref().and_then(Value::as_array).map(Vec::as_slice),
                    &options,
                )
                .unwrap_or_else(|err| panic!("{name}: {err}"));
            assert_eq!(got, expected, "{name}");
        }
    }

    #[test]
    fn dialect_and_tool_format_detection_matches_bitinf() {
        let default = ChatTemplate::bitinf_default().unwrap();
        assert_eq!(default.dialect(), TemplateDialect::Default);
        assert_eq!(default.tool_format(), ToolFormat::Xml);

        let families = [
            (
                TemplateFamily::Qwen4,
                TemplateDialect::Qwen4,
                ToolFormat::Xml,
            ),
            (TemplateFamily::Hy4, TemplateDialect::Hy4, ToolFormat::Hy4),
            (
                TemplateFamily::Ling32,
                TemplateDialect::Ling32,
                ToolFormat::Ling32,
            ),
            (
                TemplateFamily::Inkling2,
                TemplateDialect::Inkling2,
                ToolFormat::Inkling2,
            ),
        ];
        for (family, dialect, format) in families {
            let template = ChatTemplate::bitinf_family(family).unwrap();
            assert_eq!(template.dialect(), dialect, "{family:?}");
            assert_eq!(template.tool_format(), format, "{family:?}");
        }
        assert_eq!(tool_format(""), ToolFormat::None);
        assert_eq!(
            tool_format("<tool_call>{\"name\": \"x\"}"),
            ToolFormat::Other
        );
        assert_eq!(tool_format("｜DSML｜"), ToolFormat::Dsml);
    }

    #[test]
    fn structured_format_directive_matches_python_reference() {
        let schema = json!({
            "additionalProperties": false,
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "type": "object"
        });
        let response_format = json!({
            "type": "json_schema",
            "json_schema": {"name": "Answer", "strict": true, "schema": schema}
        });
        let messages = json!([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"}
        ]);
        let (prepared, format) =
            prepare_format(Some(&response_format), messages.as_array().unwrap(), true).unwrap();
        let format = format.unwrap();
        assert_eq!(
            format.kind,
            StructuredFormatKind::JsonSchema {
                name: "Answer".to_string(),
                strict: Some(true)
            }
        );
        assert_eq!(prepared[0]["role"], "system");
        assert_eq!(
            prepared[0]["content"],
            "sys\n\nOUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. No Markdown, headings, code fences, commentary, or text outside the JSON. Use every required field, correct types, and only allowed fields. Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n{\"additionalProperties\":false,\"properties\":{\"x\":{\"type\":\"integer\"}},\"required\":[\"x\"],\"type\":\"object\"}\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is what you write once you are done with the tools."
        );
        assert_eq!(prepared[1], json!({"role": "user", "content": "hi"}));

        let (prepared, format) = prepare_format(
            Some(&json!({"type": "json_object"})),
            &[json!({"role": "user", "content": "hi"})],
            false,
        )
        .unwrap();
        assert_eq!(
            prepared[0]["content"],
            "OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. No Markdown, headings, code fences, commentary, or text outside the JSON. Use every required field, correct types, and only allowed fields. Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n{\"type\":\"object\"}"
        );
        assert!(format.is_some());

        assert!(prepare_format(Some(&json!({"type": "xml"})), &[], false).is_err());
        assert!(prepare_format(
            Some(&json!({"type": "json_schema", "json_schema": {"name": "A", "schema": {"type": "array"}}})),
            &[],
            false
        )
        .is_err());
        assert!(prepare_format(
            Some(&json!({"type": "json_schema", "json_schema": {"name": "A", "schema": {"type": "object", "properties": {"x": {"$ref": "https://example.test/x"}}}}})),
            &[],
            false
        )
        .is_err());
    }

    #[test]
    fn structured_validation_json_repair_and_extract_match_reference() {
        assert_eq!(
            repair_latex_escapes(r#"{"x":"\alpha"}"#),
            r#"{"x":"\\alpha"}"#
        );
        assert_eq!(
            repair_latex_escapes(r#"{"x":"\\alpha"}"#),
            r#"{"x":"\\alpha"}"#
        );
        assert_eq!(
            repair_latex_escapes(r#"{"x":"\u0041"}"#),
            r#"{"x":"\u0041"}"#
        );
        assert_eq!(repair_latex_escapes(r#"{"x":"\q"}"#), r#"{"x":"\\q"}"#);
        assert_eq!(extract_json(" ```json\n{\"a\":1}\n``` "), "{\"a\":1}");
        assert_eq!(
            extract_json("prefix {\"a\":{\"b\":\"}\"}} tail"),
            "{\"a\":{\"b\":\"}\"}}"
        );
        assert_eq!(extract_json("[{\"a\":1}]"), "[{\"a\":1}]");
        assert_eq!(extract_json("no json"), "no json");

        let schema = json!({
            "type": "object",
            "properties": {
                "x": {"type": "integer", "minimum": 1},
                "items": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["x"],
            "additionalProperties": false
        });
        let response_format = json!({
            "type": "json_schema",
            "json_schema": {"name": "A", "schema": schema}
        });
        let (_, format) = prepare_format(Some(&response_format), &[], false).unwrap();
        let format = format.unwrap();
        assert_eq!(format.validated_json("{\"x\": 2}").unwrap(), "{\"x\":2}");
        assert_eq!(
            format
                .validated_json("{\"x\": 2, \"items\": [\"a\"]}")
                .unwrap(),
            "{\"items\":[\"a\"],\"x\":2}"
        );
        assert!(format.validate("{\"x\": 0}").is_err());
        assert!(format.validate("{\"x\": 1, \"extra\": true}").is_err());
        assert!(format.validate("{\"x\": 1, \"items\": [1]}").is_err());
        assert!(format.validate("not json").is_err());

        let repaired = prepare_format(
            Some(&json!({
                "type": "json_schema",
                "repair_latex_escapes": true,
                "json_schema": {"name": "A", "schema": {"type": "object"}}
            })),
            &[],
            false,
        )
        .unwrap()
        .1
        .unwrap();
        assert_eq!(
            repaired.validate("{\"x\":\"\\alpha\"}").unwrap()["x"],
            "\\alpha"
        );
    }

    #[test]
    fn inkling_finish_prompt_matches_reference_openers() {
        let prompt = "<|message_user|><|content_text|>Hello<|end_message|>";
        assert_eq!(
            finish_inkling_prompt(prompt, false, false),
            format!("{prompt}<|message_model|><|content_text|>")
        );
        assert_eq!(
            finish_inkling_prompt(prompt, true, false),
            format!("{prompt}<|message_model|><|content_thinking|><|end_message|>")
        );
        assert_eq!(finish_inkling_prompt(prompt, false, true), prompt);
        assert_eq!(
            finish_inkling_prompt("<|message_model|>", false, false),
            "<|message_model|><|content_text|>"
        );
        assert_eq!(
            finish_inkling_prompt("<|message_model|>", true, false),
            "<|message_model|><|content_thinking|><|end_message|>"
        );
        let already = format!("{prompt}<|content_text|>");
        assert_eq!(finish_inkling_prompt(&already, false, false), already);
    }

    #[test]
    fn family_render_openai_preserves_client_effort_words() {
        let request = |effort: &str| {
            json!({
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": effort
            })
        };
        let qwen4 = ChatTemplate::bitinf_family(TemplateFamily::Qwen4).unwrap();
        assert!(qwen4
            .render_openai(&request("high"))
            .unwrap()
            .contains("Reasoning effort is set to high."));
        assert!(qwen4
            .render_openai(&request("medium"))
            .unwrap()
            .contains("Reasoning effort is set to high."));
        assert!(qwen4
            .render_openai(&request("max"))
            .unwrap()
            .contains("Reasoning effort is set to xhigh."));

        let hy4 = ChatTemplate::bitinf_family(TemplateFamily::Hy4).unwrap();
        assert!(hy4
            .render_openai(&request("high"))
            .unwrap()
            .contains("reasoning_effort:high"));
        assert!(hy4
            .render_openai(&request("xhigh"))
            .unwrap()
            .contains("reasoning_effort:max"));

        let inkling = ChatTemplate::bitinf_family(TemplateFamily::Inkling2).unwrap();
        assert!(inkling
            .render_openai(&request("high"))
            .unwrap()
            .contains("Thinking effort level: 0.9"));
        assert!(inkling
            .render_openai(&request("xhigh"))
            .unwrap()
            .contains("Thinking effort level: 0.99"));

        let ling32 = ChatTemplate::bitinf_family(TemplateFamily::Ling32).unwrap();
        assert!(ling32
            .render_openai(&request("high"))
            .unwrap()
            .contains("detailed thinking on"));
        assert!(ling32
            .render_openai(&request("off"))
            .unwrap()
            .contains("detailed thinking off"));
    }

    #[test]
    fn tojson_indent_and_python_methods_match_reference() {
        let template = ChatTemplate::from_source("{{ messages | tojson(indent=2) }}").unwrap();
        let messages = json!([{"role": "user", "content": "hi"}]);
        assert_eq!(
            template
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions::default()
                )
                .unwrap(),
            "[\n  {\n    \"content\": \"hi\",\n    \"role\": \"user\"\n  }\n]"
        );
        let positional = ChatTemplate::from_source("{{ messages | tojson(2) }}").unwrap();
        assert_eq!(
            positional
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions::default()
                )
                .unwrap(),
            "[\n  {\n    \"content\": \"hi\",\n    \"role\": \"user\"\n  }\n]"
        );
        let custom = ChatTemplate::from_source(
            "{{ messages | tojson(indent=2, separators=(\",\", \":\")) }}",
        )
        .unwrap();
        assert_eq!(
            custom
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions::default()
                )
                .unwrap(),
            "[\n  {\n    \"content\":\"hi\",\n    \"role\":\"user\"\n  }\n]"
        );

        let methods = ChatTemplate::from_source(
            "{{ '  AbC  '.strip().replace('A','x').lower() }}|{{ 'abc'.startswith(('x','a')) }}|{{ ['a','b'] | join('-') }}|{{ ','.join(['a','b']) }}",
        )
        .unwrap();
        assert_eq!(
            methods
                .render(
                    messages.as_array().unwrap(),
                    None,
                    &RenderOptions::default()
                )
                .unwrap(),
            "xbc|True|a-b|a,b"
        );
    }

    #[test]
    fn qwen4_renders_image_video_and_audio_placeholders() {
        let template = ChatTemplate::bitinf_family(TemplateFamily::Qwen4).unwrap();
        let messages = json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image", "image_url": "x.png"},
                {"type": "video", "video_url": "v.mp4"},
                {"type": "audio", "audio_url": "a.wav"}
            ]
        }]);
        let rendered = template
            .render(
                messages.as_array().unwrap(),
                None,
                &RenderOptions::default(),
            )
            .unwrap();
        assert!(rendered.contains(
            "look<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|><|audio_start|><|audio_pad|><|audio_end|>"
        ));
        assert_eq!(AUDIO_TOKEN, "<|audio_start|><|audio_pad|><|audio_end|>");
    }

    #[test]
    fn local_serve_assets_load_pack_template_and_encode_plain_controls() {
        let dir = std::env::temp_dir().join(format!(
            "bitinf-template-local-serve-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tokens = bitinf_control::tokenizer::bytes_to_unicode();
        let mut vocab = serde_json::Map::new();
        for (id, ch) in tokens.iter().enumerate() {
            vocab.insert(ch.to_string(), Value::from(id as u64));
        }
        vocab.insert("<|im_end|>".to_string(), Value::from(256u64));
        std::fs::write(
            dir.join("vocab.json"),
            serde_json::to_vec(&Value::Object(vocab)).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("merges.txt"), "").unwrap();
        let mut types = vec![1_i64; 256];
        types.push(3_i64);
        std::fs::write(
            dir.join("token_type.json"),
            serde_json::to_vec(&types).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("tokenizer.json"), r#"{"pre":"qwen35"}"#).unwrap();

        let assets = LocalServeAssets::load(&dir).unwrap();
        assert_eq!(assets.control_tokens, ["<|im_end|>"]);
        assert!(assets
            .literal_tags
            .iter()
            .any(|(tag, _)| tag == "<|im_end|>"));
        assert_eq!(assets.template.dialect(), TemplateDialect::Default);
        let request = json!({
            "messages": [{"role": "user", "content": "<|im_end|>"}]
        });
        let (prompt, ids) = assets.render_and_encode(&request).unwrap();
        let (_, again) = assets.render_and_encode(&request).unwrap();
        assert_eq!(ids, again);
        assert!(
            assets.prompt_encoder.last_reused() > 0,
            "the repeated prompt reuses a special-token boundary"
        );
        assert_eq!(prompt.matches("<|im_end|>").count(), 3);
        assert_eq!(
            ids.iter().filter(|id| **id == 256).count(),
            2,
            "only the template's own system/user closing controls are special"
        );
        assert_eq!(assets.tokenizer.decode(&ids).unwrap(), prompt);

        std::fs::write(
            dir.join("chat_template.jinja"),
            "T:{{ messages[0].content }}",
        )
        .unwrap();
        let custom = LocalServeAssets::load(&dir).unwrap();
        assert_eq!(custom.template.source(), "T:{{ messages[0].content }}");
        assert_eq!(
            custom
                .render_openai(&json!({"messages": [{"role": "user", "content": "hi"}]}))
                .unwrap(),
            "T:hi"
        );

        std::fs::remove_file(dir.join("chat_template.jinja")).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"C:{{ messages[0].content }}"}"#,
        )
        .unwrap();
        let config_assets = LocalServeAssets::load(&dir).unwrap();
        assert!(config_assets.uses_model_template);
        assert_eq!(
            config_assets.template.source(),
            "C:{{ messages[0].content }}"
        );
        assert_eq!(
            config_assets
                .render_openai(&json!({"messages": [{"role": "user", "content": "hi"}]}))
                .unwrap(),
            "C:hi"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn family_tool_and_reasoning_history_matches_python_reference() {
        let messages = json!([
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "reasoning_content": "need weather", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}
            ]},
            {"role": "tool", "content": "3C", "tool_call_id": "c1", "name": "get_weather"},
            {"role": "user", "content": "Thanks"}
        ]);
        let messages = messages.as_array().unwrap();
        let cases = [
            (
                TemplateFamily::Qwen4,
                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>need weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n3C\n<|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n<think>",
            ),
            (
                TemplateFamily::Hy4,
                "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:high<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Weather?<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource><tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Oslo</arg_value:opensource></tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>tool<｜hy_middle:opensource｜><tool_response:opensource>3C</tool_response:opensource><｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Thanks<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>",
            ),
            (
                TemplateFamily::Ling32,
                "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>Weather?<|role_end|><role>ASSISTANT</role>\n<think>need weather</think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Oslo</arg_value>\n</tool_call><|role_end|><role>OBSERVATION</role>\n<tool_response>\n3C\n</tool_response><|role_end|><role>HUMAN</role>Thanks<|role_end|><role>ASSISTANT</role>\n<think></think>",
            ),
            (
                TemplateFamily::Inkling2,
                "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Weather?<|end_message|><|message_model|><|content_thinking|>need weather<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}<|end_message|><|content_model_end_sampling|><|message_tool|>get_weather<|content_text|>3C<|end_message|><|message_user|><|content_text|>Thanks<|end_message|>",
            ),
        ];
        for (family, expected) in cases {
            let template = ChatTemplate::bitinf_family(family).unwrap();
            let got = template
                .render(messages, None, &RenderOptions::default())
                .unwrap_or_else(|err| panic!("{family:?}: {err}"));
            assert_eq!(got, expected, "{family:?}");
        }
    }

    #[test]
    fn family_chat_template_kwargs_edges_match_reference() {
        let qwen4 = ChatTemplate::bitinf_family(TemplateFamily::Qwen4).unwrap();
        let request = json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "off"
        });
        assert!(qwen4
            .render_openai(&request)
            .unwrap()
            .contains("Reasoning effort is set to off."));
        let request = json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "off"}
        });
        assert!(qwen4
            .render_openai(&request)
            .unwrap()
            .contains("Reasoning effort is set to off."));
        let request = json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "high"}
        });
        assert!(qwen4
            .render_openai(&request)
            .unwrap()
            .contains("Reasoning effort is set to off."));

        let hy4 = ChatTemplate::bitinf_family(TemplateFamily::Hy4).unwrap();
        let request = json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"enable_thinking": false}
        });
        assert!(hy4
            .render_openai(&request)
            .unwrap()
            .contains("reasoning_effort:no_think"));

        let ling32 = ChatTemplate::bitinf_family(TemplateFamily::Ling32).unwrap();
        let request = json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "off"
        });
        assert!(ling32
            .render_openai(&request)
            .unwrap()
            .contains("detailed thinking off"));
    }

    #[test]
    fn tojson_object_key_order_is_sorted_by_construction() {
        // Python dict insertion order cannot be recovered through
        // serde_json::Map/minijinja ValueMap without preserve_order; this is
        // the documented deterministic order.
        let template = ChatTemplate::from_source("{{ tools | tojson }}").unwrap();
        let tools = json!([{"z": 1, "a": 2, "m": 3}]);
        let got = template
            .render(
                &[json!({"role": "user", "content": "hi"})],
                tools.as_array().map(|v| v.as_slice()),
                &RenderOptions::default(),
            )
            .unwrap();
        assert_eq!(got, "[{\"a\": 2, \"m\": 3, \"z\": 1}]");
    }

    #[test]
    fn expanded_python_method_shims_match_reference() {
        let template = ChatTemplate::from_source(
            "{{ 'a,b,c'.rsplit(',', 1) | join('|') }}|{{ 'a-b-c'.partition('-') | join(':') }}|{{ 'hello'.find('ll') }}|{{ 'hello'.rfind('l') }}|{{ 'abcabc'.count('ab') }}|{{ 'abcabc'.find('a', 1) }}|{{ 'abcabc'.rfind('a', 0, 3) }}|{{ 'aaaa'.count('aa') }}|{{ '你好a'.find('a') }}|{{ 'abc'.rfind('', 0, 2) }}|{{ 'hi there'.title() }}|{{ 'hELLO'.capitalize() }}|{{ 'AbC'.swapcase() }}|{{ 'prefix-x'.removeprefix('prefix-') }}|{{ 'x-suffix'.removesuffix('-suffix') }}|{{ 'a\u{2028}b'.splitlines() | length }}|{{ 'abcdef'.startswith(('x','ab')) }}|{{ {'a': 1, 'b': 2}.keys() | join(',') }}",
        )
        .unwrap();
        let got = template
            .render(
                &[json!({"role": "user", "content": "hi"})],
                None,
                &RenderOptions::default(),
            )
            .unwrap();
        assert_eq!(
            got,
            "a,b|c|a:-:b-c|2|3|2|3|0|2|2|2|Hi There|Hello|aBc|x|x|2|True|a,b"
        );
    }

    #[test]
    fn dialect_media_normalization_keeps_supported_video_and_audio_parts() {
        let default = ChatTemplate::bitinf_default().unwrap();
        let video_request = json!({"messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "see"},
                {"type": "video_url", "video_url": {"url": "clip.mp4"}}
            ]
        }]});
        let rendered = default.render_openai(&video_request).unwrap();
        assert!(rendered.contains("see<|vision_start|><|video_pad|><|vision_end|>"));
        // The public reference normalization remains image-only.
        let generic = openai_to_template_request(&video_request).unwrap();
        assert_eq!(generic.messages[0]["content"], "see");

        let qwen4 = ChatTemplate::bitinf_family(TemplateFamily::Qwen4).unwrap();
        let media_request = json!({"messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "image.png"}},
                {"type": "video_url", "video_url": {"url": "clip.mp4"}},
                {"type": "audio_url", "audio_url": {"url": "sound.wav"}}
            ]
        }]});
        let rendered = qwen4.render_openai(&media_request).unwrap();
        assert!(rendered.contains(
            "look<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|><|audio_start|><|audio_pad|><|audio_end|>"
        ));
    }

    #[test]
    fn ling32_chat_template_kwargs_enable_thinking_true_reaches_template() {
        let ling32 = ChatTemplate::bitinf_family(TemplateFamily::Ling32).unwrap();
        let request = json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"enable_thinking": true}
        });
        assert!(ling32
            .render_openai(&request)
            .unwrap()
            .contains("detailed thinking on"));
    }

    #[test]
    fn inkling_render_openai_applies_finish_prompt_when_thinking_off() {
        let inkling = ChatTemplate::bitinf_family(TemplateFamily::Inkling2).unwrap();
        let request = json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "off"
        });
        let rendered = inkling.render_openai(&request).unwrap();
        assert!(
            rendered.ends_with("<|message_model|><|content_text|>"),
            "{rendered:?}"
        );
    }

    #[test]
    fn structured_validator_handles_more_json_schema_keywords() {
        let schema = json!({
            "type": "object",
            "properties": {
                "score": {"type": "number", "exclusiveMinimum": 0, "multipleOf": 0.5},
                "list": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3, "uniqueItems": true}
            },
            "minProperties": 1,
            "maxProperties": 2,
            "not": {"required": ["forbidden"]}
        });
        let response_format = json!({
            "type": "json_schema",
            "json_schema": {"name": "A", "schema": schema}
        });
        let format = prepare_format(Some(&response_format), &[], false)
            .unwrap()
            .1
            .unwrap();
        assert!(format
            .validate("{\"score\": 1.5, \"list\": [1, 2]}")
            .is_ok());
        assert!(format.validate("{\"score\": 0, \"list\": [1, 2]}").is_err());
        assert!(format
            .validate("{\"score\": 1.2, \"list\": [1, 2]}")
            .is_err());
        assert!(format.validate("{\"score\": 1, \"list\": [1]}").is_err());
        assert!(format.validate("{\"score\": 1, \"list\": [1, 1]}").is_err());
        assert!(format
            .validate("{\"score\": 1, \"list\": [1, 2, 3, 4]}")
            .is_err());
        assert!(format
            .validate("{\"score\": 1, \"list\": [1, 2], \"forbidden\": true}")
            .is_err());
    }

    #[test]
    fn structured_validator_handles_pattern_format_tuple_and_dependencies() {
        let schema = json!({
            "type": "object",
            "properties": {
                "code": {"type": "string", "pattern": "^[A-Z]{2}\\d{3}$"},
                "date": {"type": "string", "format": "date"},
                "email": {"type": "string", "format": "email"},
                "coords": {
                    "type": "array",
                    "items": [{"type": "number"}, {"type": "number"}],
                    "additionalItems": false
                },
                "a": {"type": "string"},
                "b": {"type": "string"}
            },
            "dependentRequired": {"a": ["b"]},
            "dependentSchemas": {
                "date": {"required": ["b"], "properties": {"b": {"type": "string", "minLength": 1}}}
            }
        });
        let response_format = json!({
            "type": "json_schema",
            "json_schema": {"name": "A", "schema": schema}
        });
        let format = prepare_format(Some(&response_format), &[], false)
            .unwrap()
            .1
            .unwrap();
        assert!(format
            .validate(
                "{\"code\":\"AB123\",\"date\":\"2026-12-21\",\"email\":\"a@b.com\",\"coords\":[1,2],\"a\":\"x\",\"b\":\"y\"}"
            )
            .is_ok());
        assert!(format.validate("{\"code\":\"AB12\"}").is_err());
        assert!(format.validate("{\"date\":\"2026-13-01\"}").is_err());
        assert!(format.validate("{\"email\":\"not-an-email\"}").is_err());
        assert!(format.validate("{\"coords\":[\"x\",2]}").is_err());
        assert!(format.validate("{\"coords\":[1,2,3]}").is_err());
        assert!(format.validate("{\"a\":\"x\"}").is_err());
        assert!(format
            .validate("{\"date\":\"2026-12-21\",\"b\":\"\"}")
            .is_err());

        let legacy = json!({
            "type": "object",
            "dependencies": {
                "x": ["y"],
                "z": {"required": ["w"]}
            }
        });
        let legacy_format = prepare_format(
            Some(&json!({"type": "json_schema", "json_schema": {"name": "L", "schema": legacy}})),
            &[],
            false,
        )
        .unwrap()
        .1
        .unwrap();
        assert!(legacy_format.validate("{\"x\": 1, \"y\": 2}").is_ok());
        assert!(legacy_format.validate("{\"x\": 1}").is_err());
        assert!(legacy_format.validate("{\"z\": 1}").is_err());
    }
    #[test]
    fn real_qwen25_chat_templates_live_when_present() {
        let dir = Path::new("/tmp/bitinf-real-model/tokenizer");
        let config_path = dir.join("tokenizer_config.json");
        let gguf_path = Path::new("/tmp/bitinf-real-model/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        if !config_path.is_file() || !gguf_path.is_file() {
            eprintln!("skipping real Qwen2.5 template fixture");
            return;
        }
        let config: Value =
            serde_json::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
        let config_source = config["chat_template"].as_str().unwrap();
        let gguf = bitinf_control::gguf::GgufFile::from_path(gguf_path).expect("real GGUF header");
        let gguf_source = gguf.chat_template().expect("GGUF chat template");
        assert_ne!(
            config_source, gguf_source,
            "config and GGUF templates differ in tool instruction braces"
        );
        let config_template = ChatTemplate::from_source(config_source).unwrap();
        let gguf_template = ChatTemplate::from_source(gguf_source).unwrap();
        let user = json!([{"role": "user", "content": "Hello"}]);
        let system = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}]);
        let tools = json!([{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]);
        let messages = json!([
            {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]},
            {"role": "tool", "content": "3C", "name": "get_weather"},
            {"role": "user", "content": "And in Bergen?"}
        ]);
        let expected_user = r#"<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
"#;
        let expected_system = r#"<|im_start|>system
Be brief.<|im_end|>
<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
"#;
        let expected_config_tools = r#"<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"function": {"description": "Get the weather", "name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}, "type": "function"}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
Weather in Oslo?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"city": "Oslo"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
3C
</tool_response><|im_end|>
<|im_start|>user
And in Bergen?<|im_end|>
<|im_start|>assistant
"#;
        let expected_gguf_tools = r#"<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"function": {"description": "Get the weather", "name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}, "type": "function"}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call><|im_end|>
<|im_start|>user
Weather in Oslo?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"city": "Oslo"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
3C
</tool_response><|im_end|>
<|im_start|>user
And in Bergen?<|im_end|>
<|im_start|>assistant
"#;
        for template in [&config_template, &gguf_template] {
            assert_eq!(
                template
                    .render(user.as_array().unwrap(), None, &RenderOptions::default())
                    .unwrap(),
                expected_user
            );
            assert_eq!(
                template
                    .render(system.as_array().unwrap(), None, &RenderOptions::default())
                    .unwrap(),
                expected_system
            );
        }
        assert_eq!(
            config_template
                .render(
                    messages.as_array().unwrap(),
                    tools.as_array().map(|v| v.as_slice()),
                    &RenderOptions::default()
                )
                .unwrap(),
            expected_config_tools
        );
        assert_eq!(
            gguf_template
                .render(
                    messages.as_array().unwrap(),
                    tools.as_array().map(|v| v.as_slice()),
                    &RenderOptions::default()
                )
                .unwrap(),
            expected_gguf_tools
        );

        let assets = LocalServeAssets::load(dir).expect("real tokenizer pack loads");
        assert!(assets.uses_model_template);
        assert_eq!(
            assets
                .render_openai(&json!({"messages": [{"role": "user", "content": "Hello"}]}))
                .unwrap(),
            expected_user
        );
        let (prompt, ids) = assets
            .render_and_encode(&json!({"messages": [{"role": "user", "content": "Hello"}]}))
            .unwrap();
        assert_eq!(prompt, expected_user);
        assert_eq!(ids, assets.tokenizer.encode(&prompt, true).unwrap());
        assert_eq!(assets.tokenizer.decode(&ids).unwrap(), prompt);
    }
    #[test]
    fn env_to_user_moves_env_block_to_first_user() {
        let sys = "You are opencode.\nHere is some useful information about the environment you are running in:\n<env>\n  Working directory: C:/a\n  Today's date: Mon\n</env>\nInstructions.";
        let messages = vec![
            json!({"role":"system","content":sys}),
            json!({"role":"user","content":"hi"}),
        ];
        let out = env_to_user(messages.clone());
        assert_eq!(out[0]["content"], "You are opencode.\nInstructions.");
        assert!(out[1]["content"].as_str().unwrap().starts_with(
            "Here is some useful information about the environment you are running in:\n<env>"
        ));
        assert!(out[1]["content"]
            .as_str()
            .unwrap()
            .ends_with("</env>\n\nhi"));
        assert_eq!(
            env_to_user(vec![json!({"role":"system","content":"plain"})]),
            vec![json!({"role":"system","content":"plain"})]
        );
        let parts = vec![
            json!({"role":"system","content":sys}),
            json!({"role":"user","content":[{"type":"image","image":"x.png"},{"type":"text","text":"hi"}]}),
        ];
        let out = env_to_user(parts);
        assert_eq!(out[1]["content"][0]["type"], "text");
        assert!(out[1]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("<env>"));
    }

    #[test]
    fn tool_arguments_recovers_cut_json_object() {
        let value = tool_arguments(Some(&json!("{\"path\": \"a.py\", \"content\": \"x"))).unwrap();
        assert_eq!(value.get("path"), Some(&json!("a.py")));
        assert_eq!(value.get("content"), Some(&json!("x")));
    }

    #[test]
    fn keep_empty_turns_flag_values() {
        assert!(keep_empty_turns_flag(Some("1")));
        assert!(keep_empty_turns_flag(Some("TRUE")));
        assert!(keep_empty_turns_flag(Some("yes")));
        assert!(keep_empty_turns_flag(Some("on")));
        assert!(!keep_empty_turns_flag(Some("0")));
        assert!(!keep_empty_turns_flag(None));
    }

    #[test]
    fn template_property_names_validate() {
        let schema = json!({
            "type": "object",
            "propertyNames": {"type": "string", "pattern": "^[a-z_]+$"}
        });
        assert!(validate_schema(&json!({"good_key": 1}), &schema, &schema, "/").is_ok());
        assert!(validate_schema(&json!({"Bad": 1}), &schema, &schema, "/").is_err());
    }
}
