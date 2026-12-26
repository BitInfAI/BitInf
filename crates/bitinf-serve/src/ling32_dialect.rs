//! Translate Ling-3.2-Air text spelling into the Qwen tool-call form.
//! `<tool_call>NAME\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>\n</tool_call>`
//! becomes `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`.
//! `<think>` tags and all other text pass through untouched.

const CALL: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";
const KEY: &str = "<arg_key>";
const KEY_END: &str = "</arg_key>";
const VAL: &str = "<arg_value>";
const VAL_END: &str = "</arg_value>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Text,
    Name,
    Key,
    AfterKey,
    Value,
    Args,
}

#[derive(Debug)]
pub struct Ling32Dialect {
    state: State,
    buf: String,
    name: String,
    acc: String,
    key: String,
}

impl Default for Ling32Dialect {
    fn default() -> Self {
        Self::new()
    }
}

impl Ling32Dialect {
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
            State::Text => &[CALL],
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
            State::Text => {
                if tag == CALL {
                    self.state = State::Name;
                    self.acc.clear();
                    self.name.clear();
                }
            }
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

pub fn translate(text: &str) -> String {
    let mut dialect = Ling32Dialect::new();
    dialect.feed(text, true)
}

pub fn force_text(force: &str) -> String {
    if let Some(rest) = force.strip_prefix("<tool_call>\n") {
        let rest = rest.trim_end_matches('\n');
        if rest.is_empty() {
            return CALL.to_string();
        }
        if let Some(name) = rest
            .strip_prefix("<function=")
            .and_then(|value| value.strip_suffix('>'))
            .filter(|value| !value.contains('\n') && !value.contains('>'))
        {
            return format!("{CALL}{name}\n");
        }
    }
    force.to_string()
}

fn off_word(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "none" | "off" | "no_think" | "disabled" | "false" | "0" | "no" | "minimal"
    )
}

/// Whether a Ling-3.2 render thinks. `enable_thinking` wins, then
/// reasoning_effort/thinking_mode, then the configured default.
pub fn wants_thinking(
    kwargs: &serde_json::Map<String, serde_json::Value>,
    default_on: bool,
) -> bool {
    if let Some(value) = kwargs.get("enable_thinking") {
        if let Some(flag) = value.as_bool() {
            return flag;
        }
        if !value.is_null() {
            return !off_word(value.as_str().unwrap_or(&value.to_string()));
        }
    }
    for key in ["reasoning_effort", "thinking_mode"] {
        let Some(value) = kwargs.get(key) else {
            continue;
        };
        if value.is_null() || value.as_str().is_some_and(|text| text.is_empty()) {
            continue;
        }
        if value == false || value.as_u64() == Some(0) {
            return false;
        }
        if value == true {
            return true;
        }
        return !off_word(value.as_str().unwrap_or(&value.to_string()));
    }
    default_on
}

/// Ling template kwargs: always set enable_thinking, drop effort words the
/// template does not read.
pub fn template_kwargs(
    kwargs: &serde_json::Map<String, serde_json::Value>,
    default_on: bool,
) -> serde_json::Map<String, serde_json::Value> {
    let mut out = kwargs.clone();
    out.insert(
        "enable_thinking".to_string(),
        serde_json::Value::Bool(wants_thinking(&out, default_on)),
    );
    out.remove("reasoning_effort");
    out.remove("thinking_mode");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL_TEXT: &str = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>";
    const QWEN: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";

    fn feed_by(text: &str, size: usize) -> String {
        let mut d = Ling32Dialect::new();
        let mut out = String::new();
        let mut bytes = 0;
        while bytes < text.len() {
            let mut end = (bytes + size).min(text.len());
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            out.push_str(&d.feed(&text[bytes..end], false));
            bytes = end;
        }
        out.push_str(&d.feed("", true));
        out
    }

    #[test]
    fn translates_calls_equally_at_every_split() {
        assert_eq!(translate(CALL_TEXT), QWEN);
        let text =
            format!("Let me check.\n{CALL_TEXT}\n{CALL_TEXT}tail <b>bold</b> <think>t</think>");
        let want = translate(&text);
        assert_eq!(want.matches("<function=get_weather>").count(), 2);
        for size in 1..12 {
            assert_eq!(feed_by(&text, size), want, "split {size}");
        }
        let mut d = Ling32Dialect::new();
        let got = d.feed(&text, true);
        assert_eq!(got, want);
    }

    #[test]
    fn keeps_angle_brackets_and_json_values() {
        let mut d = Ling32Dialect::new();
        let mut out = d.feed("<tool_call>write\n<arg_key>code</arg_key>\n<arg_value>if a < b && c > d:\n    x = '</parameter>'", false);
        assert!(out.contains("if a < b && c > d:"));
        out.push_str(&d.feed("</arg_value>\n</tool_call>", true));
        assert_eq!(out, "<tool_call>\n<function=write>\n<parameter=code>\nif a < b && c > d:\n    x = '</parameter>'\n</parameter>\n</function>\n</tool_call>");
        let json = "<tool_call>f\n<arg_key>o</arg_key>\n<arg_value>{\"a\": [1, 2], \"b\": null}</arg_value>\n<arg_key>n</arg_key>\n<arg_value>1.5</arg_value>\n</tool_call>";
        assert!(
            translate(json).contains("<parameter=o>\n{\"a\": [1, 2], \"b\": null}\n</parameter>")
        );
        let think = "<think>reason about <tool_x> and </think>answer <arg_key> alone";
        assert_eq!(translate(think), think);
    }

    #[test]
    fn handles_empty_calls_cut_calls_and_force_text() {
        assert_eq!(
            translate("hi <tool_call>ping\n</tool_call> bye"),
            "hi <tool_call>\n<function=ping>\n</function>\n</tool_call> bye"
        );
        assert_eq!(
            translate("<tool_call>get_wea"),
            "<tool_call>\n<function=get_wea>"
        );
        assert_eq!(
            force_text("<tool_call>\n<function=get_weather>\n"),
            "<tool_call>get_weather\n"
        );
        assert_eq!(force_text("<tool_call>\n"), "<tool_call>");
        assert_eq!(force_text("other"), "other");
        assert_eq!(
            translate(&format!(
                "{}<arg_key>a</arg_key>\n<arg_value>1</arg_value>\n</tool_call>",
                force_text("<tool_call>\n<function=f>\n")
            )),
            "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>"
        );
    }

    #[test]
    fn ling32_thinking_kwargs_resolution() {
        use serde_json::{json, Map};
        let mut kwargs = Map::new();
        assert!(!wants_thinking(&kwargs, false));
        assert!(wants_thinking(&kwargs, true));
        kwargs.insert("enable_thinking".to_string(), json!(false));
        assert!(!wants_thinking(&kwargs, true));
        let mut effort = Map::new();
        effort.insert("reasoning_effort".to_string(), json!("medium"));
        assert!(wants_thinking(&effort, false));
        assert!(!wants_thinking(
            &Map::from_iter([("reasoning_effort".to_string(), json!("none"))]),
            true
        ));
        let out = template_kwargs(&effort, false);
        assert_eq!(out.get("enable_thinking"), Some(&json!(true)));
        assert!(out.get("reasoning_effort").is_none());
    }
}
