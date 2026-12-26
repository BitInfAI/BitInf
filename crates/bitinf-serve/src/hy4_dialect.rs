//! Translate Hy4-Flash tagged reasoning/tool-call text into the Qwen form
//! understood by [`crate::tools::parse_output`]. This is a complete-text port
//! of the reference streaming dialect: tag boundaries split across deltas are
//! held until complete, and a value may contain angle brackets or tag-like
//! text that is not the current state's expected tag.

const THINK: &str = "<think:opensource>";
const THINK_END: &str = "</think:opensource>";
const CALLS: &str = "<tool_calls:opensource>";
const CALLS_END: &str = "</tool_calls:opensource>";
const CALL: &str = "<tool_call:opensource>";
const CALL_END: &str = "</tool_call:opensource>";
const KEY: &str = "<arg_key:opensource>";
const KEY_END: &str = "</arg_key:opensource>";
const VAL: &str = "<arg_value:opensource>";
const VAL_END: &str = "</arg_value:opensource>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Text,
    Name,
    Key,
    AfterKey,
    Value,
    Args,
}

/// Stateful streaming translator, one instance per reply.
#[derive(Debug)]
pub struct Hy4Dialect {
    state: State,
    buf: String,
    name: String,
    acc: String,
    key: String,
}

impl Default for Hy4Dialect {
    fn default() -> Self {
        Self::new()
    }
}

impl Hy4Dialect {
    pub fn new() -> Self {
        Self {
            state: State::Text,
            buf: String::new(),
            name: String::new(),
            acc: String::new(),
            key: String::new(),
        }
    }

    fn tags(&self) -> &'static [&'static str] {
        match self.state {
            State::Text => &[THINK, THINK_END, CALLS, CALLS_END, CALL],
            State::Name => &[KEY, CALL_END],
            State::Key => &[KEY_END],
            State::AfterKey => &[VAL],
            State::Value => &[VAL_END],
            State::Args => &[KEY, CALL_END],
        }
    }

    fn open(&self) -> String {
        format!("<tool_call>\n<function={}>\n", self.name.trim())
    }

    fn split(&self) -> (Option<usize>, Option<&'static str>, Option<usize>) {
        let tags = self.tags();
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
        let max_tag = tags.iter().map(|tag| tag.len()).max().unwrap_or(0);
        let mut start = self.buf.len().saturating_sub(max_tag.saturating_sub(1));
        while start > 0 && !self.buf.is_char_boundary(start) {
            start -= 1;
        }
        let mut cursor = start;
        while let Some(rel) = self.buf[cursor..].find('<') {
            let index = cursor + rel;
            let tail = &self.buf[index..];
            if tags.iter().any(|tag| tag.starts_with(tail)) {
                return (None, None, Some(index));
            }
            cursor = index + 1;
        }
        (None, None, None)
    }

    fn emit_text(&mut self, chunk: &str, out: &mut String) {
        if chunk.is_empty() {
            return;
        }
        match self.state {
            State::Text | State::Value => out.push_str(chunk),
            State::Name | State::Key => self.acc.push_str(chunk),
            State::AfterKey | State::Args => {}
        }
    }

    fn handle_tag(&mut self, tag: &str, out: &mut String) {
        match self.state {
            State::Text => match tag {
                THINK => out.push_str("<think>"),
                THINK_END => out.push_str("</think>"),
                CALL => {
                    self.state = State::Name;
                    self.acc.clear();
                    self.name.clear();
                }
                _ => {}
            },
            State::Name => {
                self.name = std::mem::take(&mut self.acc);
                out.push_str(&self.open());
                if tag == KEY {
                    self.state = State::Key;
                } else {
                    out.push_str("</function>\n</tool_call>");
                    self.state = State::Text;
                }
            }
            State::Key => {
                self.key = self.acc.trim().to_string();
                self.acc.clear();
                self.state = State::AfterKey;
            }
            State::AfterKey => {
                out.push_str(&format!("<parameter={}>\n", self.key));
                self.state = State::Value;
            }
            State::Value => {
                out.push_str("\n</parameter>\n");
                self.state = State::Args;
            }
            State::Args => {
                if tag == KEY {
                    self.state = State::Key;
                } else {
                    out.push_str("</function>\n</tool_call>");
                    self.state = State::Text;
                }
            }
        }
    }

    /// Feed model text; `final` flushes partial tags and reports an unfinished
    /// call opener, matching the reference translator.
    pub fn feed(&mut self, text: &str, final_chunk: bool) -> String {
        self.buf.push_str(text);
        let mut out = String::new();
        loop {
            let (index, tag, hold) = self.split();
            if let Some(tag) = tag {
                let index = index.unwrap_or(0);
                let chunk = self.buf[..index].to_string();
                self.buf.drain(..index + tag.len());
                self.emit_text(&chunk, &mut out);
                self.handle_tag(tag, &mut out);
            } else {
                let end = if hold.is_some() && !final_chunk {
                    hold.unwrap_or(0)
                } else {
                    self.buf.len()
                };
                let chunk = self.buf[..end].to_string();
                self.buf.drain(..end);
                self.emit_text(&chunk, &mut out);
                break;
            }
        }
        if final_chunk {
            if self.state == State::Name {
                self.name = std::mem::take(&mut self.acc);
                out.push_str(self.open().trim_end_matches('\n'));
            }
            self.state = State::Text;
        }
        out
    }
}

/// Translate a finished Hy4 reply into the Qwen tool-call spelling.
pub fn translate(text: &str) -> String {
    let mut dialect = Hy4Dialect::new();
    dialect.feed(text, true)
}

/// Translate the forced-call opening used by the server prompt.
pub fn force_text(force: &str) -> String {
    if let Some(rest) = force.strip_prefix("<tool_call>\n") {
        let rest = rest.trim_end_matches('\n');
        if rest.is_empty() {
            return format!("{CALLS}{CALL}");
        }
        if let Some(name) = rest
            .strip_prefix("<function=")
            .and_then(|value| value.strip_suffix('>'))
            .filter(|value| !value.contains('\n') && !value.contains('>'))
        {
            return format!("{CALLS}{CALL}{name}");
        }
    }
    force.to_string()
}

fn effort_word(key: &str) -> &'static str {
    match key {
        "none" | "off" | "no_think" | "disabled" | "false" => "no_think",
        "minimal" | "min" | "low" | "medium" | "med" | "high" | "auto" | "default" => "high",
        "xhigh" | "max" | "maximum" => "max",
        _ => "high",
    }
}

/// Clamp a client effort / thinking_mode into Hy4's `no_think | high | max`.
pub fn normalize_effort(value: Option<&serde_json::Value>) -> String {
    match value {
        Some(serde_json::Value::Bool(false)) => "no_think".to_string(),
        None | Some(serde_json::Value::Null) => "high".to_string(),
        Some(serde_json::Value::Bool(true)) => "high".to_string(),
        Some(serde_json::Value::String(text)) if text.trim().is_empty() => "high".to_string(),
        Some(serde_json::Value::String(text)) => {
            effort_word(&text.trim().to_ascii_lowercase()).to_string()
        }
        Some(_) => "high".to_string(),
    }
}

/// Template kwargs for Hy4: `thinking_mode`/`enable_thinking` map into
/// `reasoning_effort` clamped to no_think/high/max, and no_think forces
/// `enable_thinking=false`.
pub fn template_kwargs(
    kwargs: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Map<String, serde_json::Value> {
    let mut out = kwargs.clone();
    if let Some(mode) = out.remove("thinking_mode") {
        let missing = out
            .get("reasoning_effort")
            .map(|value| value.is_null() || value.as_str().is_some_and(|text| text.is_empty()))
            .unwrap_or(true);
        if missing {
            out.insert("reasoning_effort".to_string(), mode);
        }
    }
    let enabled_false = matches!(
        out.get("enable_thinking"),
        Some(serde_json::Value::Bool(false))
    );
    if enabled_false {
        out.insert(
            "reasoning_effort".to_string(),
            serde_json::Value::String("no_think".to_string()),
        );
    } else {
        let effort = out.get("reasoning_effort").cloned();
        let missing = effort
            .as_ref()
            .map(|value| value.is_null() || value.as_str().is_some_and(|text| text.is_empty()))
            .unwrap_or(true);
        if missing {
            out.remove("reasoning_effort");
        } else {
            out.insert(
                "reasoning_effort".to_string(),
                serde_json::Value::String(normalize_effort(effort.as_ref())),
            );
        }
    }
    if out
        .get("reasoning_effort")
        .and_then(serde_json::Value::as_str)
        == Some("no_think")
    {
        out.insert(
            "enable_thinking".to_string(),
            serde_json::Value::Bool(false),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL: &str = "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    const QWEN_CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

    fn stream(text: &str, width: usize) -> String {
        let mut dialect = Hy4Dialect::new();
        let mut out = String::new();
        let mut bytes = 0;
        while bytes < text.len() {
            let mut end = (bytes + width).min(text.len());
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            out.push_str(&dialect.feed(&text[bytes..end], false));
            bytes = end;
        }
        out.push_str(&dialect.feed("", true));
        out
    }

    #[test]
    fn translates_calls_equally_at_every_split() {
        let whole = translate(CALL);
        assert_eq!(whole, QWEN_CALL);
        for width in 1..20 {
            assert_eq!(stream(CALL, width), whole, "split {width}");
        }
        let text = "<think:opensource>hmm</think:opensource>Sure.<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let want = format!("<think>hmm</think>Sure.{QWEN_CALL}");
        for width in [1, 2, 3, 5, 11, 40] {
            assert_eq!(stream(text, width), want, "split {width}");
        }
    }

    #[test]
    fn keeps_angle_brackets_in_values_and_text() {
        let value = "if a < b and x<think:opensource> or </arg_key:opensource> then <div>";
        let text = format!("<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>body</arg_key:opensource><arg_value:opensource>{value}</arg_value:opensource></tool_call:opensource></tool_calls:opensource>");
        assert_eq!(translate(&text), format!("<tool_call>\n<function=write>\n<parameter=body>\n{value}\n</parameter>\n</function>\n</tool_call>"));
        assert_eq!(
            stream("1 < 2 and <b>bold</b> <tool", 3),
            "1 < 2 and <b>bold</b> <tool"
        );
    }

    #[test]
    fn handles_two_calls_empty_arguments_and_forced_opening() {
        let text = "<tool_calls:opensource><tool_call:opensource>now</tool_call:opensource><tool_call:opensource>f<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>1</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        assert_eq!(translate(text), "<tool_call>\n<function=now>\n</function>\n</tool_call><tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(
            force_text("<tool_call>\n<function=get_weather>\n"),
            "<tool_calls:opensource><tool_call:opensource>get_weather"
        );
        assert_eq!(
            force_text("<tool_call>\n"),
            "<tool_calls:opensource><tool_call:opensource>"
        );
        assert_eq!(force_text("plain"), "plain");
    }

    #[test]
    fn effort_and_template_kwargs() {
        use serde_json::json;
        use serde_json::Map;
        assert_eq!(normalize_effort(Some(&json!(false))), "no_think");
        assert_eq!(normalize_effort(Some(&json!("low"))), "high");
        assert_eq!(normalize_effort(Some(&json!("xhigh"))), "max");
        let mut kwargs = Map::new();
        kwargs.insert("enable_thinking".to_string(), json!(false));
        kwargs.insert("reasoning_effort".to_string(), json!("max"));
        let out = template_kwargs(&kwargs);
        assert_eq!(
            out.get("reasoning_effort").and_then(|v| v.as_str()),
            Some("no_think")
        );
        assert_eq!(out.get("enable_thinking"), Some(&json!(false)));
        let mut mode = Map::new();
        mode.insert("thinking_mode".to_string(), json!("xhigh"));
        assert_eq!(
            template_kwargs(&mode)
                .get("reasoning_effort")
                .and_then(|v| v.as_str()),
            Some("max")
        );
    }
}
