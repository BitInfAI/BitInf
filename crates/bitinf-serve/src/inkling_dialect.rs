//! Translate Inkling-2-Mini channel tokens into the Qwen/JSON tool-call form
//! consumed by `crate::tools::parse_output`. The translator is stateful and
//! safe to feed in arbitrary chunks.

use serde_json::{Map, Value};

pub const MSG_MODEL: &str = "<|message_model|>";
pub const CONTENT_THINK: &str = "<|content_thinking|>";
pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const CONTENT_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const CONTENT_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const CONTENT_XML: &str = "<|content_xml|>";
pub const END_MSG: &str = "<|end_message|>";
pub const END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub const ENDOFTEXT: &str = "<|endoftext|>";

const ALL_TAGS: &[&str] = &[
    MSG_MODEL,
    CONTENT_THINK,
    CONTENT_TEXT,
    CONTENT_TOOL_ERROR,
    CONTENT_TOOL_JSON,
    CONTENT_TOOL_TEXT,
    CONTENT_XML,
    END_MSG,
    END_SAMPLING,
    ENDOFTEXT,
];
const MAX_HEADER_CHARS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Idle,
    Header,
    Think,
    ThinkEnd,
    Text,
    TextEnd,
    ToolJson,
    ToolText,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Reasoning,
    Content,
}

#[derive(Debug)]
pub struct InklingDialect {
    state: State,
    buf: String,
    header_acc: String,
    tool_acc: String,
    end_ws: String,
    emitted_visible: bool,
    calls: usize,
    in_think: bool,
}

impl Default for InklingDialect {
    fn default() -> Self {
        Self::new()
    }
}

fn tags_for(state: State) -> &'static [&'static str] {
    match state {
        State::Idle => ALL_TAGS,
        State::Think => &[
            END_MSG,
            CONTENT_TEXT,
            CONTENT_TOOL_ERROR,
            END_SAMPLING,
            ENDOFTEXT,
        ],
        State::Text => &[END_MSG, END_SAMPLING, ENDOFTEXT],
        State::Header => ALL_TAGS,
        State::ThinkEnd | State::TextEnd => ALL_TAGS,
        State::ToolJson | State::ToolText => &[END_MSG, END_SAMPLING, ENDOFTEXT],
    }
}

fn safe_json_call(name: &str, arguments: &Map<String, Value>) -> String {
    let args = serde_json::to_string(&Value::Object(arguments.clone()))
        .unwrap_or_else(|_| "{}".to_string());
    let name = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string());
    format!(
        "<tool_call>\n{{\"name\":{name},\"arguments\":{}}}\n</tool_call>",
        args.replace("</", "<\\/")
    )
}

fn parse_tool_body(header_name: &str, body: &str, kind: State, truncated: bool) -> String {
    let raw = body.trim();
    let fallback_name = header_name.trim();
    if kind == State::ToolJson {
        let mut parsed = serde_json::from_str::<Value>(raw).ok();
        if parsed.is_none() {
            if let (Some(start), Some(end)) = (raw.find('{'), raw.rfind('}')) {
                if start <= end {
                    parsed = serde_json::from_str::<Value>(&raw[start..=end]).ok();
                }
            }
        }
        if let Some(Value::Object(obj)) = parsed {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(fallback_name)
                .trim()
                .to_string();
            let mut args = obj.get("args").or_else(|| obj.get("arguments")).cloned();
            if args.is_none() {
                let mut rest = Map::new();
                for (key, value) in &obj {
                    if key != "name" {
                        rest.insert(key.clone(), value.clone());
                    }
                }
                if obj.contains_key("name") {
                    args = Some(Value::Object(rest));
                }
            }
            let args = match args.unwrap_or_else(|| Value::Object(Map::new())) {
                Value::Object(map) => map,
                Value::String(text) => match serde_json::from_str::<Value>(&text) {
                    Ok(Value::Object(map)) => map,
                    _ => {
                        let mut map = Map::new();
                        map.insert("raw".to_string(), Value::String(text));
                        map
                    }
                },
                other => {
                    let mut map = Map::new();
                    map.insert("value".to_string(), other);
                    map
                }
            };
            if !name.is_empty() {
                return safe_json_call(&name, &args);
            }
        }
        if truncated && !raw.is_empty() && !raw.starts_with('{') {
            return raw.to_string();
        }
        if !fallback_name.is_empty() {
            let mut args = Map::new();
            if !raw.is_empty() {
                args.insert("raw".to_string(), Value::String(raw.to_string()));
            }
            return safe_json_call(fallback_name, &args);
        }
        return raw.to_string();
    }
    if raw.starts_with('{') {
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(raw) {
            let name = obj
                .get("name")
                .or_else(|| obj.get("args"))
                .and_then(Value::as_str)
                .filter(|_| obj.contains_key("name"))
                .or_else(|| obj.get("name").and_then(Value::as_str))
                .map(str::trim)
                .unwrap_or_else(|| fallback_name);
            let args = obj
                .get("args")
                .or_else(|| obj.get("arguments"))
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            if !name.is_empty() {
                if let Value::Object(map) = args {
                    return safe_json_call(name, &map);
                }
            }
        }
    }
    if raw.contains("<function=") {
        return format!("<tool_call>\n{raw}\n</tool_call>");
    }
    if raw.contains("<tool_call") || raw.contains("<invoke") {
        let re = regex::Regex::new(r#"(?s)<(?:tool_call|invoke)\b[^>]*\bname=["']([^"']+)["'][^>]*>(.*?)</(?:tool_call|invoke)>"#).ok();
        if let Some(caps) = re.as_ref().and_then(|re| re.captures(raw)) {
            let name = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
            let xbody = caps.get(2).map(|m| m.as_str()).unwrap_or("");
            let pre = regex::Regex::new(r#"(?s)<(?:param|parameter)\b[^>]*\bname=["']([^"']+)["'][^>]*>(.*?)</(?:param|parameter)>"#).ok();
            let mut args = Map::new();
            if let Some(pre) = pre {
                for cap in pre.captures_iter(xbody) {
                    if let (Some(k), Some(v)) = (cap.get(1), cap.get(2)) {
                        args.insert(
                            k.as_str().trim().to_string(),
                            Value::String(v.as_str().to_string()),
                        );
                    }
                }
            }
            if !name.is_empty() {
                return safe_json_call(name, &args);
            }
        }
    }
    if !fallback_name.is_empty() {
        let mut args = Map::new();
        if !raw.is_empty() {
            args.insert("input".to_string(), Value::String(raw.to_string()));
        }
        return safe_json_call(fallback_name, &args);
    }
    raw.to_string()
}

impl InklingDialect {
    pub fn new() -> Self {
        Self {
            state: State::Idle,
            buf: String::new(),
            header_acc: String::new(),
            tool_acc: String::new(),
            end_ws: String::new(),
            emitted_visible: false,
            calls: 0,
            in_think: false,
        }
    }

    fn split(&self) -> (Option<usize>, Option<&'static str>, Option<usize>) {
        let tags = tags_for(self.state);
        let mut best: Option<(usize, &'static str)> = None;
        for &tag in tags {
            if let Some(index) = self.buf.find(tag) {
                if best.is_none() || index < best.unwrap().0 {
                    best = Some((index, tag));
                }
            }
        }
        if let Some((index, tag)) = best {
            return (Some(index), Some(tag), None);
        }
        let max_tag = ALL_TAGS.iter().map(|tag| tag.len()).max().unwrap_or(0);
        let mut start = self.buf.len().saturating_sub(max_tag.saturating_sub(1));
        while start > 0 && !self.buf.is_char_boundary(start) {
            start -= 1;
        }
        let mut cursor = start;
        while let Some(rel) = self.buf[cursor..].find("<|") {
            let index = cursor + rel;
            let tail = &self.buf[index..];
            if tags.iter().any(|tag| tag.starts_with(tail)) {
                return (None, None, Some(index));
            }
            cursor = index + 2;
        }
        if self.buf.ends_with('<') && tags.iter().any(|tag| tag.starts_with('<')) {
            return (None, None, Some(self.buf.len() - 1));
        }
        (None, None, None)
    }

    fn emit_typed(&mut self, chunk: &str, out: &mut Vec<(Channel, String)>) {
        if chunk.is_empty() {
            return;
        }
        match self.state {
            State::Think => out.push((Channel::Reasoning, chunk.to_string())),
            State::ThinkEnd => {
                if chunk.trim().is_empty() {
                    self.end_ws.push_str(chunk);
                } else {
                    let mut text = String::from(END_MSG);
                    text.push_str(&self.end_ws);
                    text.push_str(chunk);
                    out.push((Channel::Reasoning, text));
                    self.end_ws.clear();
                    self.state = State::Think;
                }
            }
            State::TextEnd => {
                if chunk.trim().is_empty() {
                    self.end_ws.push_str(chunk);
                } else {
                    let mut text = String::from(END_MSG);
                    text.push_str(&self.end_ws);
                    text.push_str(chunk);
                    out.push((Channel::Content, text));
                    self.emitted_visible = true;
                    self.end_ws.clear();
                    self.state = State::Text;
                }
            }
            State::Idle => {
                out.push((Channel::Content, chunk.to_string()));
                if !chunk.trim().is_empty() {
                    self.emitted_visible = true;
                    self.state = State::Text;
                }
            }
            State::Text => {
                out.push((Channel::Content, chunk.to_string()));
                if !chunk.trim().is_empty() {
                    self.emitted_visible = true;
                }
            }
            State::Header => {
                self.header_acc.push_str(chunk);
                if self.header_acc.contains('\n')
                    || self.header_acc.chars().count() > MAX_HEADER_CHARS
                {
                    let text = std::mem::take(&mut self.header_acc);
                    out.push((Channel::Content, text));
                    self.emitted_visible = true;
                    self.state = State::Text;
                }
            }
            State::ToolJson | State::ToolText => self.tool_acc.push_str(chunk),
        }
    }

    fn close_channel(&mut self, out: &mut Vec<(Channel, String)>) {
        match self.state {
            State::ToolJson | State::ToolText => {
                let rendered = parse_tool_body(&self.header_acc, &self.tool_acc, self.state, false);
                if !rendered.is_empty() {
                    if rendered.contains("<tool_call>") {
                        self.calls += 1;
                    }
                    out.push((Channel::Content, rendered));
                    self.emitted_visible = true;
                }
                self.tool_acc.clear();
                self.header_acc.clear();
            }
            State::Header => {
                if !self.header_acc.is_empty() {
                    let text = std::mem::take(&mut self.header_acc);
                    out.push((Channel::Content, text));
                    self.emitted_visible = true;
                }
            }
            State::Think | State::ThinkEnd => self.end_ws.clear(),
            State::TextEnd => self.end_ws.clear(),
            _ => {}
        }
    }

    fn handle_tag_typed(&mut self, tag: &str, out: &mut Vec<(Channel, String)>) {
        if tag == END_SAMPLING || tag == ENDOFTEXT {
            self.close_channel(out);
            self.state = State::Idle;
            return;
        }
        if tag == END_MSG {
            match self.state {
                State::Think => {
                    self.end_ws.clear();
                    self.state = State::ThinkEnd;
                }
                State::ThinkEnd => {
                    out.push((Channel::Reasoning, format!("{END_MSG}{}", self.end_ws)));
                    self.end_ws.clear();
                }
                State::Text => {
                    self.end_ws.clear();
                    self.state = State::TextEnd;
                }
                State::TextEnd => {
                    out.push((Channel::Content, format!("{END_MSG}{}", self.end_ws)));
                    self.emitted_visible = true;
                    self.end_ws.clear();
                }
                _ => {
                    self.close_channel(out);
                    self.state = State::Idle;
                }
            }
            return;
        }
        if tag == MSG_MODEL {
            self.close_channel(out);
            self.state = State::Header;
            self.header_acc.clear();
            return;
        }
        if tag == CONTENT_THINK {
            self.close_channel(out);
            self.header_acc.clear();
            self.state = State::Think;
            return;
        }
        if tag == CONTENT_TEXT || tag == CONTENT_TOOL_ERROR {
            if matches!(self.state, State::Think | State::ThinkEnd | State::TextEnd) {
                self.close_channel(out);
            }
            self.header_acc.clear();
            self.state = State::Text;
            return;
        }
        if tag == CONTENT_TOOL_JSON {
            if matches!(self.state, State::Think | State::ThinkEnd | State::TextEnd) {
                self.close_channel(out);
            }
            self.state = State::ToolJson;
            self.tool_acc.clear();
            return;
        }
        if tag == CONTENT_TOOL_TEXT || tag == CONTENT_XML {
            if matches!(self.state, State::Think | State::ThinkEnd | State::TextEnd) {
                self.close_channel(out);
            }
            self.state = State::ToolText;
            self.tool_acc.clear();
        }
    }

    fn finish_typed(&mut self, out: &mut Vec<(Channel, String)>) {
        if self.state == State::Header && !self.header_acc.is_empty() {
            let text = std::mem::take(&mut self.header_acc);
            out.push((Channel::Content, text));
            self.emitted_visible = true;
        } else if matches!(self.state, State::ToolJson | State::ToolText)
            && (!self.tool_acc.trim().is_empty() || !self.header_acc.trim().is_empty())
        {
            let rendered = parse_tool_body(&self.header_acc, &self.tool_acc, self.state, true);
            if !rendered.is_empty() {
                if rendered.contains("<tool_call>") {
                    self.calls += 1;
                }
                out.push((Channel::Content, rendered));
                self.emitted_visible = true;
            }
        }
        self.header_acc.clear();
        self.tool_acc.clear();
        self.end_ws.clear();
        self.state = State::Idle;
    }

    /// Whether the model is currently inside an Inkling thinking block.
    pub fn reasoning_now(&self) -> bool {
        matches!(self.state, State::Think | State::ThinkEnd)
    }

    /// A clean point to close thinking: no partial tag is held and the
    /// block-end lookahead is not waiting for confirmation.
    pub fn clean(&self) -> bool {
        self.buf.is_empty() && self.state != State::ThinkEnd
    }

    pub fn feed_channels(&mut self, text: &str, final_chunk: bool) -> Vec<(Channel, String)> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        loop {
            let (index, tag, hold) = self.split();
            if let Some(tag) = tag {
                let index = index.unwrap_or(0);
                let chunk = self.buf[..index].to_string();
                self.buf.drain(..index + tag.len());
                self.emit_typed(&chunk, &mut out);
                if tags_for(self.state).contains(&tag) {
                    self.handle_tag_typed(tag, &mut out);
                } else {
                    self.emit_typed(tag, &mut out);
                }
            } else {
                let end = if hold.is_some() && !final_chunk {
                    hold.unwrap_or(0)
                } else {
                    self.buf.len()
                };
                let chunk = self.buf[..end].to_string();
                self.buf.drain(..end);
                self.emit_typed(&chunk, &mut out);
                break;
            }
        }
        if final_chunk {
            self.finish_typed(&mut out);
        }
        out
    }

    pub fn feed(&mut self, text: &str, final_chunk: bool) -> String {
        let mut out = String::new();
        for (channel, chunk) in self.feed_channels(text, final_chunk) {
            match channel {
                Channel::Reasoning => {
                    if !self.in_think {
                        out.push_str("<think>");
                        self.in_think = true;
                    }
                    out.push_str(&chunk);
                }
                Channel::Content => {
                    if self.in_think {
                        out.push_str("</think>");
                        self.in_think = false;
                    }
                    out.push_str(&chunk);
                }
            }
        }
        if final_chunk && self.in_think {
            out.push_str("</think>");
            self.in_think = false;
        }
        out
    }
}

pub fn translate(text: &str) -> String {
    let mut dialect = InklingDialect::new();
    dialect.feed(text, true)
}

pub fn force_text(force: &str) -> String {
    if let Some(rest) = force.strip_prefix("<tool_call>\n") {
        let rest = rest.trim_end_matches('\n');
        let name = rest
            .strip_prefix("<function=")
            .and_then(|value| value.strip_suffix('>'))
            .filter(|value| !value.contains('\n') && !value.contains('>'));
        if let Some(name) = name {
            let name_json = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string());
            return format!("{MSG_MODEL}{name}{CONTENT_TOOL_JSON}{{\"name\":{name_json},\"args\":");
        }
        if rest.is_empty() {
            return MSG_MODEL.to_string();
        }
    }
    force.to_string()
}

/// Inkling's own reasoning wrap-up text for a spent thinking budget.
pub const REASONING_WRAP_UP: &str =
    "\n\nI have thought about this long enough; time to give my answer.<|end_message|>";

fn effort_level(word: &str) -> Option<f64> {
    match word {
        "none" => Some(0.0),
        "minimal" => Some(0.1),
        "low" => Some(0.2),
        "medium" => Some(0.7),
        "high" => Some(0.9),
        "xhigh" | "max" => Some(0.99),
        _ => None,
    }
}

fn effort_word(key: &str) -> Option<&'static str> {
    match key {
        "none" | "off" | "no_think" | "disabled" | "false" | "0" | "0.0" => Some("none"),
        "minimal" | "min" => Some("minimal"),
        "low" => Some("low"),
        "medium" | "med" => Some("medium"),
        "high" | "auto" | "default" => Some("high"),
        "xhigh" => Some("xhigh"),
        "max" | "maximum" => Some("max"),
        _ => None,
    }
}

/// Client effort -> template word or a number in (0, 0.99].
pub fn normalize_effort(value: Option<&Value>) -> Result<Value, String> {
    match value {
        None => Ok(Value::String("low".to_string())),
        Some(Value::Bool(false)) => Ok(Value::String("none".to_string())),
        Some(Value::Bool(true)) => Ok(Value::String("low".to_string())),
        Some(Value::Number(number)) => {
            let n = number.as_f64().unwrap_or(0.2);
            if n <= 0.0 {
                Ok(Value::String("none".to_string()))
            } else if n > 0.99 {
                Ok(Value::String("max".to_string()))
            } else {
                Ok(Value::from(n))
            }
        }
        Some(Value::String(text)) if text.trim().is_empty() => Ok(Value::String("low".to_string())),
        Some(Value::String(text)) => {
            let key = text.trim().to_ascii_lowercase();
            if let Some(word) = effort_word(&key) {
                return Ok(Value::String(word.to_string()));
            }
            if let Ok(n) = key.parse::<f64>() {
                return normalize_effort(Some(&Value::from(n)));
            }
            Err(format!(
                "unknown reasoning effort {text:?}: use none, minimal, low, medium, high or max (or a number from 0 to 0.99)"
            ))
        }
        Some(_) => Err("unknown reasoning effort value".to_string()),
    }
}

fn effort_value_level(value: &Value) -> f64 {
    match value {
        Value::String(word) => effort_level(word).unwrap_or(0.2),
        Value::Number(number) => number.as_f64().unwrap_or(0.2),
        _ => 0.0,
    }
}

/// The template level requested by kwargs: `(word-or-number, numeric level)`.
pub fn effort_of(kwargs: &Map<String, Value>) -> Result<(Value, f64), String> {
    let word = if matches!(kwargs.get("enable_thinking"), Some(Value::Bool(false))) {
        Value::String("none".to_string())
    } else {
        normalize_effort(kwargs.get("reasoning_effort"))?
    };
    let level = effort_value_level(&word);
    Ok((word, level))
}

pub fn thinking_on(kwargs: &Map<String, Value>) -> Result<bool, String> {
    Ok(effort_of(kwargs)?.1 > 0.0)
}

/// Template kwargs: normalize effort, set enable_thinking from numeric level,
/// drop thinking_mode.
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
    let mut out = kwargs.clone();
    out.remove("thinking_mode");
    let (word, level) = effort_of(&out)?;
    out.insert("reasoning_effort".to_string(), word);
    out.insert("enable_thinking".to_string(), Value::Bool(level > 0.0));
    Ok(out)
}

/// Token that opens a trailing system turn.
pub const TAIL_ROLE_TEXT: &str = "<|message_system|>";
/// The template's own trailing effort line.
pub const EFFORT_TAIL_TURN: &str =
    "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>";
pub const TAIL_TURN_MAX_TOKENS: usize = 64;
pub const TAIL_TURN_AFTER: usize = 16;

/// Prompt-end checkpoint position: last token, or one token before a trailing
/// effort turn found within the last 64 tokens after the first 16.
pub fn ckpt_position(ids: &[usize], tail_role_token: Option<usize>) -> usize {
    let n = ids.len();
    if n == 0 {
        return 0;
    }
    let at = n - 1;
    let Some(tail) = tail_role_token else {
        return at;
    };
    let mut index = n - 1;
    while index > TAIL_TURN_AFTER && n - index <= TAIL_TURN_MAX_TOKENS {
        if ids[index] == tail {
            return at.min(index - 1);
        }
        index -= 1;
    }
    at
}

/// Read the value after `--tail-role-token`; `None` when absent/invalid.
pub fn tail_role_token_of(args: &[String]) -> Option<usize> {
    args.iter()
        .position(|arg| arg == "--tail-role-token")
        .and_then(|index| args.get(index + 1))
        .and_then(|value| value.parse::<usize>().ok())
}

/// Format a level like the template: "0" for none, else the number.
pub fn level_text(level: f64) -> String {
    if level == 0.0 {
        "0".to_string()
    } else {
        format!("{level}")
    }
}

/// `(base level word, trailing effort turn)` for the effort-at-the-end option.
pub fn effort_tail(kwargs: &Map<String, Value>) -> Result<(Value, String), String> {
    let base = normalize_effort(None)?;
    let base_map = {
        let mut map = Map::new();
        map.insert("reasoning_effort".to_string(), base.clone());
        map
    };
    let (_, base_level) = effort_of(&base_map)?;
    let (_, level) = effort_of(kwargs)?;
    if level == base_level {
        return Ok((base, String::new()));
    }
    Ok((base, EFFORT_TAIL_TURN.replace("{}", &level_text(level))))
}

const EMPTY_THINK_MARK: &str = "\u{e000}bitinf-inkling-empty-thinking\u{e001}";

fn mark_forced_thinking(messages: Vec<Value>) -> Vec<Value> {
    if messages.is_empty() {
        return messages;
    }
    if messages.iter().any(|message| {
        serde_json::to_string(message)
            .unwrap_or_default()
            .contains(EMPTY_THINK_MARK)
    }) {
        return messages;
    }
    let last = messages.len() - 1;
    messages
        .into_iter()
        .enumerate()
        .map(|(index, message)| {
            let mut message = message;
            if index != last {
                if let Some(object) = message.as_object_mut() {
                    let assistant = object.get("role").and_then(Value::as_str) == Some("assistant");
                    let no_reasoning = object
                        .get("reasoning_content")
                        .map(|value| value.is_null() || value.as_str().is_some_and(str::is_empty))
                        .unwrap_or(true);
                    let no_name = object.get("name").map(Value::is_null).unwrap_or(true);
                    let has_content = object
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .is_some_and(|calls| !calls.is_empty())
                        || object.get("content").is_some_and(|value| {
                            !value.is_null() && value.as_str().is_some_and(|text| !text.is_empty())
                        });
                    if assistant && no_reasoning && no_name && has_content {
                        object.insert(
                            "reasoning_content".to_string(),
                            Value::String(EMPTY_THINK_MARK.to_string()),
                        );
                    }
                }
            }
            message
        })
        .collect()
}

/// Canonicalize assistant tool_call arguments from JSON strings to objects for
/// Inkling's template, and mark earlier assistant turns when a tools prompt
/// must end with an empty thinking turn. Pass the same `has_tools`/`thinking`
/// to [`finish_prompt`].
pub fn prepare_messages(messages: &[Value], has_tools: bool, thinking: bool) -> Vec<Value> {
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        let mut message = message.clone();
        let mut changed = false;
        if let Some(object) = message.as_object_mut() {
            if let Some(calls) = object.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls {
                    let Some(function) = call.get_mut("function").and_then(Value::as_object_mut)
                    else {
                        continue;
                    };
                    let arguments = function.get("arguments").cloned();
                    match arguments {
                        Some(Value::String(text)) => {
                            changed = true;
                            let parsed = serde_json::from_str::<Value>(if text.trim().is_empty() {
                                "{}"
                            } else {
                                &text
                            })
                            .unwrap_or_else(|_| serde_json::json!({"raw": text}));
                            function.insert(
                                "arguments".to_string(),
                                if parsed.is_object() {
                                    parsed
                                } else {
                                    serde_json::json!({"value": parsed})
                                },
                            );
                        }
                        Some(Value::Null) | None => {
                            changed = true;
                            function.insert("arguments".to_string(), serde_json::json!({}));
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        let _ = changed;
        out.push(message);
    }
    if has_tools && !thinking {
        mark_forced_thinking(out)
    } else {
        out
    }
}

/// Append the explicit non-thinking assistant opener for Inkling prompts.
pub fn finish_prompt(prompt: &str, has_tools: bool, forced: bool, thinking: bool) -> String {
    let mut prompt = prompt.replace(EMPTY_THINK_MARK, "");
    if prompt.is_empty() || forced || thinking {
        return prompt;
    }
    let empty_think = format!("{MSG_MODEL}{CONTENT_THINK}{END_MSG}");
    if prompt.ends_with(CONTENT_TEXT)
        || prompt.ends_with(CONTENT_TOOL_JSON)
        || prompt.ends_with(CONTENT_TOOL_TEXT)
        || prompt.ends_with(&empty_think)
    {
        return prompt;
    }
    if prompt.ends_with(MSG_MODEL) {
        if has_tools {
            prompt.push_str(CONTENT_THINK);
            prompt.push_str(END_MSG);
        } else {
            prompt.push_str(CONTENT_TEXT);
        }
        return prompt;
    }
    if has_tools {
        prompt.push_str(&empty_think);
    } else {
        prompt.push_str(&format!("{MSG_MODEL}{CONTENT_TEXT}"));
    }
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn translates_json_tool_call_with_channels() {
        let raw = "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>Sure.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|content_model_end_sampling|>";
        let translated = translate(raw);
        assert!(translated.contains("<think>plan</think>"));
        assert!(translated.contains("Sure."));
        assert!(translated.contains("<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n</tool_call>"));
    }

    #[test]
    fn translate_is_split_invariant_and_preserves_text() {
        let raw = "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>answer<|end_message|>";
        let whole = translate(raw);
        for width in 1..20 {
            let mut d = InklingDialect::new();
            let mut out = String::new();
            let mut bytes = 0;
            while bytes < raw.len() {
                let mut end = (bytes + width).min(raw.len());
                while !raw.is_char_boundary(end) {
                    end -= 1;
                }
                out.push_str(&d.feed(&raw[bytes..end], false));
                bytes = end;
            }
            out.push_str(&d.feed("", true));
            assert_eq!(out, whole, "split {width}");
        }
        assert_eq!(translate("plain text"), "plain text");
    }

    #[test]
    fn effort_and_template_kwargs_match_levels() {
        assert_eq!(
            normalize_effort(Some(&json!(false))).unwrap(),
            json!("none")
        );
        assert_eq!(
            normalize_effort(Some(&json!("medium"))).unwrap(),
            json!("medium")
        );
        assert_eq!(normalize_effort(Some(&json!(1.5))).unwrap(), json!("max"));
        assert!(normalize_effort(Some(&json!("bogus"))).is_err());
        let mut kwargs = Map::new();
        kwargs.insert("enable_thinking".to_string(), json!(false));
        kwargs.insert("reasoning_effort".to_string(), json!("high"));
        assert_eq!(effort_of(&kwargs).unwrap(), (json!("none"), 0.0));
        assert!(!thinking_on(&kwargs).unwrap());
        let out = template_kwargs(&kwargs).unwrap();
        assert_eq!(out.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(out.get("reasoning_effort"), Some(&json!("none")));
        let mut on = Map::new();
        on.insert("reasoning_effort".to_string(), json!("medium"));
        assert!(thinking_on(&on).unwrap());
    }

    #[test]
    fn prepare_messages_and_finish_prompt() {
        let messages = vec![
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}]
            }),
            serde_json::json!({"role":"user","content":"hi"}),
            serde_json::json!({"role":"assistant","content":""}),
        ];
        let prepared = prepare_messages(&messages, true, false);
        assert_eq!(
            prepared[0]["tool_calls"][0]["function"]["arguments"]["a"],
            serde_json::json!(1)
        );
        assert_eq!(
            prepared[0]["reasoning_content"].as_str(),
            Some(EMPTY_THINK_MARK)
        );
        assert_eq!(prepared[2].get("reasoning_content"), None);
        let untooled = prepare_messages(&messages, false, false);
        assert!(untooled[0].get("reasoning_content").is_none());
        assert!(finish_prompt("prompt", true, false, false)
            .ends_with("<|message_model|><|content_thinking|><|end_message|>"));
        assert!(finish_prompt("prompt", false, false, false)
            .ends_with("<|message_model|><|content_text|>"));
        assert_eq!(finish_prompt("prompt", true, false, true), "prompt");
        assert_eq!(finish_prompt("prompt", true, true, false), "prompt");
    }

    #[test]
    fn checkpoint_and_effort_tail_helpers() {
        let mut ids: Vec<usize> = (0..31).collect();
        ids[20] = 99;
        assert_eq!(ckpt_position(&ids, Some(99)), 19);
        assert_eq!(ckpt_position(&ids, None), 30);
        assert_eq!(
            tail_role_token_of(&["x".into(), "--tail-role-token".into(), "99".into()]),
            Some(99)
        );
        assert_eq!(level_text(0.0), "0");
        assert_eq!(level_text(0.9), "0.9");
        let mut kwargs = Map::new();
        kwargs.insert("reasoning_effort".to_string(), json!("high"));
        let (base, tail) = effort_tail(&kwargs).unwrap();
        assert_eq!(base, json!("low"));
        assert!(tail.contains("Thinking effort level: 0.9"));
        let mut kernel = Map::new();
        kernel.insert("reasoning_effort".to_string(), json!("low"));
        assert_eq!(effort_tail(&kernel).unwrap().1, "");
    }

    #[test]
    fn tool_text_and_force_text() {
        let raw = "<|message_model|>write<|content_invoke_tool_text|>{\"name\":\"write\",\"args\":{\"path\":\"a\"}}<|end_message|>";
        assert!(translate(raw).contains(
            "<tool_call>\n{\"name\":\"write\",\"arguments\":{\"path\":\"a\"}}\n</tool_call>"
        ));
        assert!(force_text("<tool_call>\n<function=get_weather>\n").starts_with("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":"));
        assert_eq!(force_text("<tool_call>\n"), MSG_MODEL);
        assert_eq!(force_text("plain"), "plain");
    }

    #[test]
    fn reasoning_state_helpers() {
        let mut d = InklingDialect::new();
        assert!(!d.reasoning_now());
        assert!(d.clean());
        d.feed("<|content_thinking|>plan", false);
        assert!(d.reasoning_now());
        d.feed("<|end_message|>", false);
        assert!(!d.clean());
        d.feed("answer<|end_message|>", true);
        assert!(!d.reasoning_now());
    }
}
