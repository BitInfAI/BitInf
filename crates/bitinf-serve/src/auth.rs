//! API-key authentication primitives ported from reference's serving layer.
//!
//! Reference behavior (reference `4f07a6b18`):
//!
//! * `terminal/serve/server.py` — `Service._authorized`,
//!   `Service._authorized_telemetry`, and the per-key admission limits in
//!   `KeyLimits` / `api_key_limits_of`.
//! * `terminal/serve/server_parts/http_api.py` — `key_list`, `api_key_of`,
//!   `key_matches`, `matched_key`.
//!
//! The module is deliberately standard-library only: header parsing, the
//! constant-time comparisons, JSON decoding for the `api_keys` block, and the
//! admission-limit validation are all self-contained and require no runtime,
//! engine, network, or clock access.

use std::collections::HashSet;
use std::fmt;

/// Name of the shared bucket in `KeyLimits`; the config may not use it.
pub const OTHER_KEYS_NAME: &str = "(other keys)";

/// Error message returned by the reference server for a refused request.
pub const UNAUTHORIZED_MESSAGE: &str = "missing or wrong API key";

const BEARER_PREFIX: &[u8] = b"bearer ";
const MAX_JSON_DEPTH: usize = 128;

// ---------------------------------------------------------------------------
// Authorization headers
// ---------------------------------------------------------------------------

/// `str.isspace()` in the reference: Rust's Unicode whitespace plus the four
/// ASCII separator control characters Python also treats as whitespace.
fn is_python_whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

fn strip_python_whitespace(s: &str) -> &str {
    s.trim_matches(is_python_whitespace)
}

/// Extract the token from a `Bearer <token>` authorization value.
///
/// The reference uses `auth[7:].strip()` when `auth.lower().startswith(
/// "bearer ")`. Consequently:
///
/// * the scheme is matched case-insensitively, but a literal space must follow
///   it (`"Bearer\tkey"` is not a bearer header);
/// * surrounding whitespace around the token is removed;
/// * `Some("")` is returned for `"Bearer "` — the header was a bearer header,
///   so the caller must not fall back to `x-api-key`.
pub fn bearer_token(authorization: &str) -> Option<&str> {
    let bytes = authorization.as_bytes();
    if bytes.len() >= BEARER_PREFIX.len()
        && bytes[..BEARER_PREFIX.len()].eq_ignore_ascii_case(BEARER_PREFIX)
    {
        Some(strip_python_whitespace(
            &authorization[BEARER_PREFIX.len()..],
        ))
    } else {
        None
    }
}

/// The API-key candidate a request presents.
///
/// Mirrors `_authorized` exactly: a bearer `Authorization` header wins and
/// suppresses the `x-api-key` fallback even when its token is empty; a
/// non-bearer `Authorization` header (or no header) falls back to `x-api-key`;
/// no candidate becomes `""`, which matches no usable configured key.
pub fn api_key_from_headers<'a>(
    authorization: Option<&'a str>,
    x_api_key: Option<&'a str>,
) -> &'a str {
    match authorization {
        Some(value) => match bearer_token(value) {
            Some(token) => token,
            None => x_api_key.unwrap_or(""),
        },
        None => x_api_key.unwrap_or(""),
    }
}

// ---------------------------------------------------------------------------
// Constant-time comparison and key matching
// ---------------------------------------------------------------------------

/// Compare two byte strings without an early exit on the first differing byte.
///
/// For equal-length inputs every byte is inspected and the result depends only
/// on the accumulated XOR. Unequal lengths never compare equal (including when
/// the differing suffix is all zero bytes). Like `hmac.compare_digest`, the
/// length itself is not hidden.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = if a.len() == b.len() { 0u8 } else { 1u8 };
    let shared = a.len().min(b.len());
    for i in 0..shared {
        diff |= a[i] ^ b[i];
    }
    // Include the unshared suffix in the accumulation so the work does not
    // stop at min(len); the length flag above already fixes the outcome.
    for &byte in &a[shared..] {
        diff |= byte;
    }
    for &byte in &b[shared..] {
        diff |= byte;
    }
    diff == 0
}

/// Encode a header string the way Python's `latin-1`/`replace` does.
fn encode_latin1_replace(value: &str) -> Vec<u8> {
    value
        .chars()
        .map(|c| {
            let code = c as u32;
            if code <= 0xFF {
                code as u8
            } else {
                b'?'
            }
        })
        .collect()
}

/// Encode a configured key as Latin-1, or `None` when it has characters that
/// Latin-1 cannot represent (Python raises `UnicodeEncodeError` there).
fn encode_latin1_lossless(value: &str) -> Option<Vec<u8>> {
    value
        .chars()
        .map(|c| {
            let code = c as u32;
            if code <= 0xFF {
                Some(code as u8)
            } else {
                None
            }
        })
        .collect()
}

fn wire_matches(raw: &[u8], key: &str) -> bool {
    let mut ok = constant_time_eq(raw, key.as_bytes());
    if let Some(latin1) = encode_latin1_lossless(key) {
        ok |= constant_time_eq(raw, &latin1);
    }
    ok
}

/// The configured key a request's header value presents.
///
/// `given` is a header value as Latin-1-decoded text. It is encoded back to
/// bytes with replacement (as `key_matches` does), then compared in constant
/// time with each configured key in its UTF-8 form and, when possible, its
/// Latin-1 form. This makes both wire encodings of a non-ASCII key pass.
///
/// Every configured key is compared regardless of an earlier hit. If several
/// accepted entries equal the given value, the first accepted entry wins.
pub fn matched_key<'a, S: AsRef<str>>(given: &str, accepted: &'a [S]) -> Option<&'a str> {
    let raw = encode_latin1_replace(given);
    let mut hit = None;
    for entry in accepted {
        let key = entry.as_ref();
        // `key_list` drops empty entries of a configured list.
        if key.is_empty() {
            continue;
        }
        let ok = wire_matches(&raw, key);
        if ok && hit.is_none() {
            hit = Some(key);
        }
    }
    hit
}

/// Whether `given` matches any accepted configured key.
///
/// Same comparison as [`matched_key`], including comparing every key and
/// testing both header byte forms.
pub fn key_matches<S: AsRef<str>>(given: &str, accepted: &[S]) -> bool {
    matched_key(given, accepted).is_some()
}

// ---------------------------------------------------------------------------
// Authorization decision
// ---------------------------------------------------------------------------

/// Result of the API-key gate for one inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthDecision<'a> {
    /// No API key is configured; the request is admitted without an identity.
    NoKeyRequired,
    /// The request presented one of the configured keys. The matched key is
    /// the identity used for per-key admission limits.
    Authorized(&'a str),
    /// At least one key is configured and the presented token matched none.
    Unauthorized,
}

impl<'a> AuthDecision<'a> {
    /// Whether the request passes the gate.
    pub fn is_allowed(self) -> bool {
        !matches!(self, AuthDecision::Unauthorized)
    }

    /// The matched configured key, for keyed requests that passed.
    pub fn authorized_key(self) -> Option<&'a str> {
        match self {
            AuthDecision::Authorized(key) => Some(key),
            _ => None,
        }
    }
}

/// Decide an already-extracted API-key candidate against the accepted keys.
///
/// An empty accepted set is the reference's keyless server (`_authorized`
/// returns true before looking at headers).
pub fn authorize<'a, S: AsRef<str>>(accepted: &'a [S], given: &str) -> AuthDecision<'a> {
    if accepted.is_empty() {
        return AuthDecision::NoKeyRequired;
    }
    match matched_key(given, accepted) {
        Some(key) => AuthDecision::Authorized(key),
        None => AuthDecision::Unauthorized,
    }
}

/// Apply the header extraction and the authorization gate together.
///
/// This is the port of `_authorized`: keyless servers admit everything, keyed
/// servers require a Bearer token or `x-api-key` that matches an accepted key.
pub fn authorize_headers<'a, S: AsRef<str>>(
    accepted: &'a [S],
    authorization: Option<&str>,
    x_api_key: Option<&str>,
) -> AuthDecision<'a> {
    if accepted.is_empty() {
        return AuthDecision::NoKeyRequired;
    }
    let given = api_key_from_headers(authorization, x_api_key);
    authorize(accepted, given)
}

// ---------------------------------------------------------------------------
// API-key admission policies
// ---------------------------------------------------------------------------

/// One validated row of the `api_keys` config block.
///
/// `name`, `max_concurrent` and `reserved_capacity` carry the admission rules.
/// `key` is the configured secret the row belongs to; it is never included in
/// status rows or errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiKeyPolicy {
    /// The configured API key, stripped of surrounding whitespace.
    pub key: String,
    /// Display name (`"key <n>"` when the config omits one).
    pub name: String,
    /// Maximum requests of this key in flight; `None` means unlimited by this
    /// policy (the reach still applies).
    pub max_concurrent: Option<usize>,
    /// Slots reserved for this key alone; other keys' reach shrinks by it.
    pub reserved_capacity: usize,
}

/// The policies parsed from an `api_keys` block, plus the reference server's
/// non-fatal start-up warnings.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParsedApiKeyPolicies {
    /// Policies in config order.
    pub policies: Vec<ApiKeyPolicy>,
    /// Warnings reference prints to stdout (without trailing newlines).
    pub warnings: Vec<String>,
}

impl ParsedApiKeyPolicies {
    /// Whether the config named no limited keys.
    pub fn is_empty(&self) -> bool {
        self.policies.is_empty()
    }
}

/// Validation failures from parsing the `api_keys` block.
///
/// Messages match reference's `ValueError` text, including naming entries by
/// their position rather than by their key so a failed start never spills a
/// configured secret into logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    /// The supplied `api_keys` text was not valid JSON.
    InvalidJson { message: String },
    /// The `api_keys` value was neither absent/empty nor an object.
    NotObject,
    /// An entry's key was empty, whitespace-only, or `"none"`.
    UnusableKey { entry: usize },
    /// An entry's policy was neither an object nor null.
    PolicyNotObject { entry: usize },
    /// An entry used fields outside the three supported limit fields.
    UnknownFields { entry: usize, fields: Vec<String> },
    /// An entry tried to use the shared bucket's reserved name.
    ReservedName { entry: usize },
    /// `max_concurrent` was not an integer of at least 1.
    InvalidMaxConcurrent { entry: usize },
    /// `reserved_capacity` was not an integer of at least 0.
    InvalidReservedCapacity { entry: usize },
    /// Two entries resolved to the same display name.
    DuplicateName,
    /// Other keys' reservations left this policy's key no slot at all.
    NoSlot { name: String, slots: usize },
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuthError::InvalidJson { message } => {
                write!(f, "api_keys is not valid JSON: {message}")
            }
            AuthError::NotObject => write!(
                f,
                "api_keys must be an object: {{\"the-key\": {{\"max_concurrent\": ..., \"reserved_capacity\": ...}}}}"
            ),
            AuthError::UnusableKey { entry } => {
                write!(f, "api_keys entry {entry} is not a usable key (empty, or \"none\")")
            }
            AuthError::PolicyNotObject { entry } => {
                write!(f, "api_keys entry {entry} must be an object (or null)")
            }
            AuthError::UnknownFields { entry, fields } => {
                let listed = fields
                    .iter()
                    .map(|field| python_repr_str(field))
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(
                    f,
                    "api_keys entry {entry} says {listed}, which is not a limit (the fields are name, max_concurrent, reserved_capacity)"
                )
            }
            AuthError::ReservedName { entry } => {
                write!(f, "api_keys entry {entry} may not be named \"{OTHER_KEYS_NAME}\"")
            }
            AuthError::InvalidMaxConcurrent { entry } => write!(
                f,
                "api_keys entry {entry}: max_concurrent must be a whole number of requests, at least 1"
            ),
            AuthError::InvalidReservedCapacity { entry } => write!(
                f,
                "api_keys entry {entry}: reserved_capacity must be a whole number of slots, 0 or more"
            ),
            AuthError::DuplicateName => write!(
                f,
                "api_keys: two entries share a name; names must differ (GET /status shows them)"
            ),
            AuthError::NoSlot { name, slots } => write!(
                f,
                "api_keys: the reservations of the other keys leave \"{name}\" no slot of a {slots}-slot server (raise \"parallel\" or lower \"reserved_capacity\")"
            ),
        }
    }
}

impl std::error::Error for AuthError {}

/// Parse the `api_keys` config block from its JSON text.
///
/// `json` is the value of `api_keys` itself, e.g. the object shown in
/// reference's config. `null`, `""`, and `{}` mean no policies. `slots` is the
/// server's starting `parallel` value; reservations are validated against it.
///
/// Parsing is order-preserving: `serde_json::Value` stores objects in a map
/// whose iteration order is not necessarily source order, while reference assigns
/// defaults (`key 1`, `key 2`, ...) and reports policies in config order.
pub fn parse_api_key_policies(json: &str, slots: usize) -> Result<ParsedApiKeyPolicies, AuthError> {
    let value = JsonParser::new(json).parse_document()?;
    policies_from_value(&value, slots)
}

/// Parse a whole config object and validate its `api_keys` member.
///
/// A missing `api_keys` member is the same as `null` (no policies). This keeps
/// source order from the config text so positional default names match reference.
pub fn parse_api_key_policies_from_config(
    config_json: &str,
    slots: usize,
) -> Result<ParsedApiKeyPolicies, AuthError> {
    let root = JsonParser::new(config_json).parse_document()?;
    let JsonValue::Object(entries) = root else {
        return Err(AuthError::InvalidJson {
            message: "config root is not an object".to_owned(),
        });
    };
    let value = entries
        .into_iter()
        .find(|(key, _)| key == "api_keys")
        .map(|(_, value)| value)
        .unwrap_or(JsonValue::Null);
    policies_from_value(&value, slots)
}

fn policies_from_value(value: &JsonValue, slots: usize) -> Result<ParsedApiKeyPolicies, AuthError> {
    let entries = match value {
        JsonValue::Null => return Ok(ParsedApiKeyPolicies::default()),
        JsonValue::String(text) if text.is_empty() => return Ok(ParsedApiKeyPolicies::default()),
        JsonValue::Object(entries) if entries.is_empty() => {
            return Ok(ParsedApiKeyPolicies::default())
        }
        JsonValue::Object(entries) => entries,
        _ => return Err(AuthError::NotObject),
    };

    let mut policies = Vec::with_capacity(entries.len());
    for (position, (raw_key, raw_policy)) in entries.iter().enumerate() {
        let entry = position + 1;
        let key = strip_python_whitespace(raw_key);
        if key.is_empty() || key.to_lowercase() == "none" {
            return Err(AuthError::UnusableKey { entry });
        }

        let fields: &[(String, JsonValue)] = match raw_policy {
            JsonValue::Null => &[],
            JsonValue::Object(fields) => fields,
            _ => return Err(AuthError::PolicyNotObject { entry }),
        };

        let mut unknown: Vec<&str> = fields
            .iter()
            .map(|(name, _)| name.as_str())
            .filter(|name| !matches!(*name, "name" | "max_concurrent" | "reserved_capacity"))
            .collect();
        unknown.sort_unstable();
        if !unknown.is_empty() {
            return Err(AuthError::UnknownFields {
                entry,
                fields: unknown.into_iter().map(str::to_owned).collect(),
            });
        }

        let get = |field: &str| {
            fields
                .iter()
                .find_map(|(name, value)| (name == field).then_some(value))
        };

        let default_name = format!("key {entry}");
        let name = match get("name") {
            Some(value) if !json_is_falsy(value) => {
                let text = python_str(value);
                let trimmed = strip_python_whitespace(&text);
                if trimmed.is_empty() {
                    default_name
                } else {
                    trimmed.to_owned()
                }
            }
            _ => default_name,
        };
        if name == OTHER_KEYS_NAME {
            return Err(AuthError::ReservedName { entry });
        }

        let max_concurrent = match get("max_concurrent") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Number(raw)) => {
                let Some(value) = parse_whole_json_number(raw) else {
                    return Err(AuthError::InvalidMaxConcurrent { entry });
                };
                if value < 1 {
                    return Err(AuthError::InvalidMaxConcurrent { entry });
                }
                let value = usize::try_from(value)
                    .map_err(|_| AuthError::InvalidMaxConcurrent { entry })?;
                Some(value)
            }
            _ => return Err(AuthError::InvalidMaxConcurrent { entry }),
        };

        let reserved_capacity = match get("reserved_capacity") {
            None | Some(JsonValue::Null) => 0,
            Some(JsonValue::Number(raw)) => {
                let Some(value) = parse_whole_json_number(raw) else {
                    return Err(AuthError::InvalidReservedCapacity { entry });
                };
                if value < 0 {
                    return Err(AuthError::InvalidReservedCapacity { entry });
                }
                usize::try_from(value).map_err(|_| AuthError::InvalidReservedCapacity { entry })?
            }
            _ => return Err(AuthError::InvalidReservedCapacity { entry }),
        };

        policies.push(ApiKeyPolicy {
            key: key.to_owned(),
            name,
            max_concurrent,
            reserved_capacity,
        });
    }

    let mut names = HashSet::with_capacity(policies.len());
    for policy in &policies {
        if !names.insert(policy.name.as_str()) {
            return Err(AuthError::DuplicateName);
        }
    }

    let slots_i = slots as i128;
    let reserved_all: i128 = policies
        .iter()
        .map(|policy| policy.reserved_capacity as i128)
        .sum();
    let mut warnings = Vec::new();
    for policy in &policies {
        let others = reserved_all - policy.reserved_capacity as i128;
        let reach = slots_i - others;
        if reach < 1 {
            return Err(AuthError::NoSlot {
                name: policy.name.clone(),
                slots,
            });
        }
        if let Some(max_concurrent) = policy.max_concurrent {
            if max_concurrent as i128 > reach {
                warnings.push(format!(
                    "{} api_keys: \"{}\" may run {} at once, but only {} of the {} slots are its reach (the rest are reserved): the limit that holds is the reach",
                    crate::compat::LOG_PREFIX, policy.name, max_concurrent, reach, slots
                ));
            }
        }
    }
    if reserved_all >= slots_i {
        warnings.push(format!(
            "{} api_keys: the reservations cover every slot: a request with a key that has no reserved_capacity of its own never gets one",
            crate::compat::LOG_PREFIX
        ));
    }

    Ok(ParsedApiKeyPolicies { policies, warnings })
}

fn parse_whole_json_number(raw: &str) -> Option<i128> {
    if raw.bytes().any(|byte| matches!(byte, b'.' | b'e' | b'E')) {
        return None;
    }
    raw.parse::<i128>().ok()
}

fn json_is_falsy(value: &JsonValue) -> bool {
    match value {
        JsonValue::Null => true,
        JsonValue::Bool(flag) => !flag,
        JsonValue::Number(raw) => raw.parse::<f64>().is_ok_and(|number| number == 0.0),
        JsonValue::String(text) => text.is_empty(),
        JsonValue::Array(items) => items.is_empty(),
        JsonValue::Object(entries) => entries.is_empty(),
    }
}

/// Python's `str(value)` for the JSON values that can appear in `name`.
fn python_str(value: &JsonValue) -> String {
    match value {
        JsonValue::String(text) => text.clone(),
        other => python_repr(other),
    }
}

/// Python's `repr(value)` for JSON values (used for non-string names and
/// unknown-field diagnostics).
fn python_repr(value: &JsonValue) -> String {
    match value {
        JsonValue::Null => "None".to_owned(),
        JsonValue::Bool(true) => "True".to_owned(),
        JsonValue::Bool(false) => "False".to_owned(),
        JsonValue::Number(raw) => raw.clone(),
        JsonValue::String(text) => python_repr_str(text),
        JsonValue::Array(items) => {
            let inner = items.iter().map(python_repr).collect::<Vec<_>>().join(", ");
            format!("[{inner}]")
        }
        JsonValue::Object(entries) => {
            let inner = entries
                .iter()
                .map(|(key, value)| format!("{}: {}", python_repr_str(key), python_repr(value)))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{inner}}}")
        }
    }
}

fn python_repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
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
            ch if ch.is_control() => {
                let code = ch as u32;
                if code <= 0xFF {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code <= 0xFFFF {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
            ch => out.push(ch),
        }
    }
    out.push(quote);
    out
}

// ---------------------------------------------------------------------------
// Minimal ordering-preserving JSON reader (standard library only)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

struct JsonParser<'a> {
    text: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            pos: 0,
            depth: 0,
        }
    }

    fn error(&self, message: &str) -> AuthError {
        AuthError::InvalidJson {
            message: format!("{message} at byte {}", self.pos),
        }
    }

    fn parse_document(mut self) -> Result<JsonValue, AuthError> {
        self.skip_whitespace();
        let value = self.parse_value()?;
        self.skip_whitespace();
        if self.pos != self.text.len() {
            return Err(self.error("unexpected trailing characters"));
        }
        Ok(value)
    }

    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.peek() {
            if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.pos).copied()
    }

    fn consume(&mut self, expected: u8) -> Result<(), AuthError> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.error("unexpected character"))
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, AuthError> {
        match self.peek() {
            Some(b'n') => {
                self.literal("null")?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                self.literal("true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.literal("false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'"') => Ok(JsonValue::String(self.parse_string()?)),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => Ok(JsonValue::Number(self.parse_number()?)),
            Some(_) => Err(self.error("unexpected character")),
            None => Err(self.error("unexpected end of input")),
        }
    }

    fn literal(&mut self, word: &str) -> Result<(), AuthError> {
        if self.text[self.pos..].starts_with(word) {
            self.pos += word.len();
            Ok(())
        } else {
            Err(self.error("invalid literal"))
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, AuthError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(self.error("nesting is too deep"));
        }
        self.consume(b'[')?;
        self.skip_whitespace();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            self.skip_whitespace();
            items.push(self.parse_value()?);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_whitespace();
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.error("expected ',' or ']'")),
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Array(items))
    }

    fn parse_object(&mut self) -> Result<JsonValue, AuthError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(self.error("nesting is too deep"));
        }
        self.consume(b'{')?;
        self.skip_whitespace();
        let mut entries: Vec<(String, JsonValue)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some(b'"') {
                return Err(self.error("expected a string key"));
            }
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.consume(b':')?;
            self.skip_whitespace();
            let value = self.parse_value()?;
            // Python's json reader keeps the last value for a repeated key at
            // the position of the first occurrence.
            if let Some((_, existing)) = entries.iter_mut().find(|(name, _)| *name == key) {
                *existing = value;
            } else {
                entries.push((key, value));
            }
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_whitespace();
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.error("expected ',' or '}'")),
            }
        }
        self.depth -= 1;
        Ok(JsonValue::Object(entries))
    }

    fn parse_string(&mut self) -> Result<String, AuthError> {
        self.consume(b'"')?;
        let mut out = String::new();
        loop {
            let Some(byte) = self.peek() else {
                return Err(self.error("unterminated string"));
            };
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let Some(escape) = self.peek() else {
                        return Err(self.error("unterminated escape"));
                    };
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let first = self.parse_hex4()?;
                            let code = if (0xD800..=0xDBFF).contains(&first) {
                                if self.peek() != Some(b'\\')
                                    || self.text.as_bytes().get(self.pos + 1) != Some(&b'u')
                                {
                                    return Err(self.error("unpaired high surrogate"));
                                }
                                self.pos += 2;
                                let second = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&second) {
                                    return Err(self.error("invalid low surrogate"));
                                }
                                0x10000 + ((first as u32 - 0xD800) << 10) + (second as u32 - 0xDC00)
                            } else if (0xDC00..=0xDFFF).contains(&first) {
                                return Err(self.error("unpaired low surrogate"));
                            } else {
                                first as u32
                            };
                            let Some(ch) = char::from_u32(code) else {
                                return Err(self.error("invalid unicode escape"));
                            };
                            out.push(ch);
                        }
                        _ => return Err(self.error("invalid escape")),
                    }
                }
                0x00..=0x1F => return Err(self.error("control character in string")),
                _ => {
                    let Some(ch) = self.text[self.pos..].chars().next() else {
                        return Err(self.error("invalid UTF-8"));
                    };
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, AuthError> {
        let end = self.pos + 4;
        let Some(digits) = self.text.as_bytes().get(self.pos..end) else {
            return Err(self.error("short unicode escape"));
        };
        let mut value = 0u16;
        for &digit in digits {
            let nibble = match digit {
                b'0'..=b'9' => digit - b'0',
                b'a'..=b'f' => digit - b'a' + 10,
                b'A'..=b'F' => digit - b'A' + 10,
                _ => return Err(self.error("invalid unicode escape")),
            };
            value = (value << 4) | nibble as u16;
        }
        self.pos = end;
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<String, AuthError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.error("leading zero in number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.error("invalid number")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error("invalid fraction"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error("invalid exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(self.text[start..self.pos].to_owned())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn key_list(keys: &[&str]) -> Vec<String> {
        keys.iter().map(|key| (*key).to_owned()).collect()
    }

    fn header_from_bytes(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| char::from(*byte)).collect()
    }

    #[test]
    fn bearer_extraction_matches_reference_rules() {
        assert_eq!(bearer_token("Bearer abc"), Some("abc"));
        assert_eq!(bearer_token("bearer   abc  "), Some("abc"));
        assert_eq!(
            bearer_token("BEARER token with space"),
            Some("token with space")
        );
        assert_eq!(bearer_token("Bearer \t\n token \u{1c}"), Some("token"));
        assert_eq!(bearer_token("Bearer \u{00a0}token\u{3000}"), Some("token"));
        assert_eq!(bearer_token("Bearer "), Some(""));
        assert_eq!(bearer_token("Bearer \t "), Some(""));
        assert_eq!(bearer_token("Bearer\tabc"), None);
        assert_eq!(bearer_token("Bearer"), None);
        assert_eq!(bearer_token("Basic abc"), None);
        assert_eq!(bearer_token(""), None);
        assert_eq!(bearer_token(" Bearer abc"), None);
        assert_eq!(bearer_token("bearer\u{000c}abc"), None);
        assert_eq!(bearer_token("Bearer ü"), Some("ü"));
    }

    #[test]
    fn header_candidate_prefers_bearer_and_preserves_no_fallback_cases() {
        assert_eq!(
            api_key_from_headers(Some("Bearer abc"), Some("other")),
            "abc"
        );
        assert_eq!(
            api_key_from_headers(Some("Basic xyz"), Some("fallback")),
            "fallback"
        );
        assert_eq!(api_key_from_headers(None, Some("fallback")), "fallback");
        assert_eq!(api_key_from_headers(Some("Bearer "), Some("fallback")), "");
        assert_eq!(
            api_key_from_headers(Some("Bearer wrong"), Some("right")),
            "wrong"
        );
        assert_eq!(api_key_from_headers(None, None), "");
        assert_eq!(api_key_from_headers(Some(""), Some("fallback")), "fallback");
        assert_eq!(
            api_key_from_headers(Some("Bearer\tabc"), Some("fallback")),
            "fallback"
        );
        assert_eq!(api_key_from_headers(Some("bearer  abc "), None), "abc");
    }

    #[test]
    fn constant_time_comparison_is_correct_for_equal_and_unequal_lengths() {
        assert!(constant_time_eq(b"", b""));
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(!constant_time_eq(b"secret", b"secreT"));
        assert!(!constant_time_eq(b"secret", b"secre"));
        assert!(!constant_time_eq(b"a", b"a\0"));
        assert!(!constant_time_eq(b"\0", b"\0\0"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(constant_time_eq(&[0, 255, 7], &[0, 255, 7]));
    }

    #[test]
    fn matched_key_returns_the_configured_key_and_first_duplicate() {
        let two = key_list(&["k1", "k2"]);
        assert_eq!(matched_key("k1", &two), Some("k1"));
        assert_eq!(matched_key("k2", &two), Some("k2"));
        assert_eq!(matched_key("k3", &two), None);
        assert_eq!(matched_key("", &key_list(&["k1"])), None);
        assert!(key_matches("k2", &two));
        assert!(!key_matches("k3", &two));
        let duplicate = key_list(&["same", "same"]);
        assert_eq!(matched_key("same", &duplicate), Some("same"));
    }

    #[test]
    fn non_ascii_keys_match_utf8_and_latin1_wire_forms() {
        let key = "schlüssel";
        let accepted = key_list(&[key]);

        // A UTF-8 wire value arrives through a Latin-1-decoding server as the
        // UTF-8 bytes mapped one-to-one onto Unicode code points.
        let utf8_form = header_from_bytes(key.as_bytes());
        assert_eq!(matched_key(&utf8_form, &accepted), Some(key));

        // A Latin-1 wire value arrives as the key's own characters.
        assert_eq!(matched_key(key, &accepted), Some(key));
        assert!(key_matches(&utf8_form, &accepted));
        assert!(key_matches(key, &accepted));
        assert!(!key_matches("schlussel", &accepted));
    }

    #[test]
    fn a_key_beyond_latin1_still_matches_its_utf8_wire_form() {
        let key = "clé-🔑";
        let accepted = key_list(&[key]);
        let utf8_form = header_from_bytes(key.as_bytes());
        assert_eq!(matched_key(&utf8_form, &accepted), Some(key));

        // A Rust string holding the actual emoji cannot represent a Latin-1
        // wire header; Python's encode(..., "replace") turns its code point
        // into '?', which matches no configured key.
        assert_eq!(matched_key(key, &accepted), None);
    }

    #[test]
    fn authorization_decisions_follow_the_reference_gate() {
        let keys = key_list(&["k1", "k2"]);
        assert_eq!(
            authorize_headers(&keys, Some("Bearer k2"), None),
            AuthDecision::Authorized("k2")
        );
        assert_eq!(
            authorize_headers(&keys, Some("Basic x"), Some("k1")),
            AuthDecision::Authorized("k1")
        );
        assert_eq!(
            authorize_headers(&keys, None, None),
            AuthDecision::Unauthorized
        );
        assert_eq!(
            authorize_headers(&keys, Some("Bearer "), Some("k1")),
            AuthDecision::Unauthorized
        );
        assert_eq!(
            authorize_headers(&keys, Some("Bearer nope"), Some("k1")),
            AuthDecision::Unauthorized
        );

        let no_keys: Vec<String> = Vec::new();
        assert_eq!(
            authorize_headers(&no_keys, None, None),
            AuthDecision::NoKeyRequired
        );
        assert_eq!(
            authorize_headers(&no_keys, Some("Bearer anything"), Some("x")),
            AuthDecision::NoKeyRequired
        );
        assert_eq!(authorize(&keys, "k1"), AuthDecision::Authorized("k1"));
        assert!(AuthDecision::Authorized("k1").is_allowed());
        assert!(AuthDecision::NoKeyRequired.is_allowed());
        assert!(!AuthDecision::Unauthorized.is_allowed());
        assert_eq!(AuthDecision::Authorized("k1").authorized_key(), Some("k1"));
        assert_eq!(AuthDecision::NoKeyRequired.authorized_key(), None);
        assert_eq!(AuthDecision::Unauthorized.authorized_key(), None);
    }

    #[test]
    fn policy_shape_matches_the_reference_example() {
        let parsed = parse_api_key_policies(
            r#"{
                "hermes-key": {"name": "hermes", "max_concurrent": 1},
                "ha-key": {"name": "home assistant", "max_concurrent": 1, "reserved_capacity": 1}
            }"#,
            2,
        )
        .unwrap();
        assert_eq!(
            parsed
                .policies
                .iter()
                .map(|p| (p.key.as_str(), p.max_concurrent, p.reserved_capacity))
                .collect::<Vec<_>>(),
            vec![("hermes-key", Some(1), 0), ("ha-key", Some(1), 1)]
        );
        assert_eq!(
            parsed
                .policies
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>(),
            vec!["hermes", "home assistant"]
        );
        assert!(parsed.warnings.is_empty());
    }

    #[test]
    fn bare_keys_get_default_names_and_limits() {
        let parsed = parse_api_key_policies(r#"{"a": null, "b": {}}"#, 2).unwrap();
        assert_eq!(
            parsed
                .policies
                .iter()
                .map(|p| (p.max_concurrent, p.reserved_capacity))
                .collect::<Vec<_>>(),
            vec![(None, 0), (None, 0)]
        );
        assert_eq!(
            parsed
                .policies
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>(),
            vec!["key 1", "key 2"]
        );
    }

    #[test]
    fn absent_or_empty_blocks_mean_no_policies() {
        for text in ["null", "\"\"", "{}", "  null  "] {
            let parsed = parse_api_key_policies(text, 2).unwrap();
            assert!(parsed.policies.is_empty(), "text {text}");
            assert!(parsed.warnings.is_empty(), "text {text}");
        }
        let from_config = parse_api_key_policies_from_config(r#"{"parallel": 2}"#, 2).unwrap();
        assert!(from_config.is_empty());
        let from_config =
            parse_api_key_policies_from_config(r#"{"api_keys": {"k": {"max_concurrent": 1}}}"#, 1)
                .unwrap();
        assert_eq!(from_config.policies[0].key, "k");
    }

    #[test]
    fn source_order_is_preserved_for_default_names() {
        let parsed =
            parse_api_key_policies(r#"{"z-key": null, "a-key": null, "m-key": null}"#, 3).unwrap();
        assert_eq!(
            parsed
                .policies
                .iter()
                .map(|p| (p.key.as_str(), p.name.as_str()))
                .collect::<Vec<_>>(),
            vec![("z-key", "key 1"), ("a-key", "key 2"), ("m-key", "key 3")]
        );
    }

    #[test]
    fn repeated_json_keys_keep_the_last_value_at_the_first_position() {
        let parsed = parse_api_key_policies(
            r#"{"k": {"name": "first"}, "j": {}, "k": {"name": "last"}}"#,
            2,
        )
        .unwrap();
        assert_eq!(
            parsed
                .policies
                .iter()
                .map(|p| (p.key.as_str(), p.name.as_str()))
                .collect::<Vec<_>>(),
            vec![("k", "last"), ("j", "key 2")]
        );
    }

    #[test]
    fn reservations_that_leave_a_key_no_slot_fail() {
        let error = parse_api_key_policies(
            r#"{"a": {"reserved_capacity": 2}, "b": {"reserved_capacity": 2}}"#,
            2,
        )
        .unwrap_err();
        assert_eq!(
            error,
            AuthError::NoSlot {
                name: "key 1".to_owned(),
                slots: 2
            }
        );
        assert_eq!(
            error.to_string(),
            "api_keys: the reservations of the other keys leave \"key 1\" no slot of a 2-slot server (raise \"parallel\" or lower \"reserved_capacity\")"
        );
    }

    #[test]
    fn reserved_slot_is_out_of_other_keys_reach() {
        let parsed = parse_api_key_policies(
            r#"{"ha": {"name": "ha", "reserved_capacity": 1}, "hk": {"name": "hermes"}}"#,
            2,
        )
        .unwrap();
        assert_eq!(parsed.policies[0].reserved_capacity, 1);
        assert_eq!(parsed.policies[1].name, "hermes");
        assert!(parsed.warnings.is_empty());

        let too_many = parse_api_key_policies(
            r#"{"a": {"name": "a", "reserved_capacity": 1}, "b": {"name": "b", "reserved_capacity": 1}}"#,
            2,
        )
        .unwrap();
        assert_eq!(
            too_many.warnings,
            vec![format!(
                "{} api_keys: the reservations cover every slot: a request with a key that has no reserved_capacity of its own never gets one",
                crate::compat::LOG_PREFIX
            )]
        );
    }

    #[test]
    fn max_concurrent_beyond_reach_warns_but_parses() {
        let parsed = parse_api_key_policies(
            r#"{"ha": {"name": "ha", "reserved_capacity": 1}, "hk": {"name": "hermes", "max_concurrent": 2}}"#,
            2,
        )
        .unwrap();
        assert_eq!(parsed.policies[1].max_concurrent, Some(2));
        assert_eq!(
            parsed.warnings,
            vec![format!(
                "{} api_keys: \"hermes\" may run 2 at once, but only 1 of the 2 slots are its reach (the rest are reserved): the limit that holds is the reach",
                crate::compat::LOG_PREFIX
            )]
        );
    }

    #[test]
    fn names_are_trimmed_defaulted_and_checked_for_the_shared_bucket() {
        let parsed = parse_api_key_policies(
            r#"{"a": {"name": "  hermes  "}, "b": {"name": "   "}, "c": null}"#,
            3,
        )
        .unwrap();
        assert_eq!(
            parsed
                .policies
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>(),
            vec!["hermes", "key 2", "key 3"]
        );
        assert_eq!(
            parse_api_key_policies(r#"{"a": {"name": "(other keys)"}}"#, 1).unwrap_err(),
            AuthError::ReservedName { entry: 1 }
        );
        assert_eq!(
            parse_api_key_policies(r#"{"a": {"name": "x"}, "b": {"name": "x"}}"#, 2).unwrap_err(),
            AuthError::DuplicateName
        );
        assert_eq!(
            parse_api_key_policies(r#"{"a": {"name": " x "}, "b": {"name": "x"}}"#, 2).unwrap_err(),
            AuthError::DuplicateName
        );
    }

    #[test]
    fn bad_entries_stop_the_start() {
        let bad = [
            r#"["k1"]"#,
            r#""k1""#,
            r#"{"": {}}"#,
            r#"{"  ": {}}"#,
            r#"{"none": {}}"#,
            r#"{"k": "max 1"}"#,
            r#"{"k": {"max_concurrent": 0}}"#,
            r#"{"k": {"max_concurrent": true}}"#,
            r#"{"k": {"max_concurrent": "1"}}"#,
            r#"{"k": {"max_concurrent": 1.0}}"#,
            r#"{"k": {"max_concurrent": 1e0}}"#,
            r#"{"k": {"reserved_capacity": -1}}"#,
            r#"{"k": {"reserved_capacity": 1.5}}"#,
            r#"{"k": {"reserved_capacity": true}}"#,
            r#"{"k": {"reserved_capacity": "1"}}"#,
            r#"{"k": {"nonsense": 1}}"#,
            r#"{"k": {"max_concurrent": 1, "max_concurent": 1}}"#,
        ];
        for text in bad {
            assert!(
                parse_api_key_policies(text, 2).is_err(),
                "expected an error for {text}"
            );
        }
    }

    #[test]
    fn invalid_limits_use_the_reference_error_variants() {
        assert_eq!(
            parse_api_key_policies(r#"{"k": {"max_concurrent": 0}}"#, 2).unwrap_err(),
            AuthError::InvalidMaxConcurrent { entry: 1 }
        );
        assert_eq!(
            parse_api_key_policies(r#"{"k": {"reserved_capacity": -1}}"#, 2).unwrap_err(),
            AuthError::InvalidReservedCapacity { entry: 1 }
        );
        assert_eq!(
            parse_api_key_policies(r#"{"k": "max 1"}"#, 2).unwrap_err(),
            AuthError::PolicyNotObject { entry: 1 }
        );
        assert_eq!(
            parse_api_key_policies(r#"{"none": {}}"#, 2).unwrap_err(),
            AuthError::UnusableKey { entry: 1 }
        );
        assert_eq!(
            parse_api_key_policies(r#"["k1"]"#, 2).unwrap_err(),
            AuthError::NotObject
        );
    }

    #[test]
    fn config_errors_name_the_place_not_the_key() {
        let secret = "s3cret-key";
        let bad = [
            format!(r#"{{"{secret}": "max 1"}}"#),
            format!(r#"{{"{secret}": {{"nonsense": 1}}}}"#),
            format!(r#"{{"{secret}": {{"max_concurrent": 0}}}}"#),
            format!(r#"{{"{secret}": {{"max_concurrent": "1"}}}}"#),
            format!(r#"{{"{secret}": {{"reserved_capacity": -1}}}}"#),
            format!(r#"{{"{secret}": {{"reserved_capacity": 1.5}}}}"#),
            format!(r#"{{"{secret}": {{"name": "(other keys)"}}}}"#),
        ];
        for text in bad {
            let error = parse_api_key_policies(&text, 2).unwrap_err();
            assert!(
                !error.to_string().contains(secret),
                "secret leaked: {error}"
            );
            assert!(
                error.to_string().contains("entry 1"),
                "entry not named: {error}"
            );
        }
    }

    #[test]
    fn unknown_fields_are_sorted_and_python_reprd() {
        let error = parse_api_key_policies(r#"{"k": {"z": 1, "a": 2}}"#, 2).unwrap_err();
        assert_eq!(
            error,
            AuthError::UnknownFields {
                entry: 1,
                fields: vec!["a".to_owned(), "z".to_owned()]
            }
        );
        assert_eq!(
            error.to_string(),
            "api_keys entry 1 says 'a', 'z', which is not a limit (the fields are name, max_concurrent, reserved_capacity)"
        );
    }

    #[test]
    fn scalar_names_follow_pythons_str_and_falsy_rules() {
        let parsed = parse_api_key_policies(
            r#"{"a": {"name": true}, "b": {"name": 42}, "c": {"name": false}, "d": {"name": 0}}"#,
            4,
        )
        .unwrap();
        assert_eq!(
            parsed
                .policies
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>(),
            vec!["True", "42", "key 3", "key 4"]
        );
    }

    #[test]
    fn malformed_json_is_reported_as_invalid_json() {
        for text in [
            "",
            "{",
            r#"{"k": }"#,
            r#"{"k": {},}"#,
            r#"{"k": {"max_concurrent": 01}}"#,
            r#"{"k": {"max_concurrent": +1}}"#,
            r#"{"k": {"name": "\uD800"}}"#,
            "null trailing",
        ] {
            let error = parse_api_key_policies(text, 2).unwrap_err();
            assert!(
                matches!(error, AuthError::InvalidJson { .. }),
                "text {text:?} produced {error:?}"
            );
        }
        let error = parse_api_key_policies_from_config("[]", 2).unwrap_err();
        assert!(matches!(error, AuthError::InvalidJson { .. }));
    }

    #[test]
    fn json_strings_decode_escapes_and_surrogate_pairs() {
        let parsed = parse_api_key_policies(
            r#"{"k\u0065y": {"name": "\u0068\u00e9 \ud83d\udd11 \"q\" / \\ \n"}}"#,
            1,
        )
        .unwrap();
        assert_eq!(parsed.policies[0].key, "key");
        // The name is stripped, so the trailing decoded newline is removed.
        assert_eq!(parsed.policies[0].name, "hé 🔑 \"q\" / \\");
    }

    #[test]
    fn keys_are_trimmed_and_none_is_case_insensitive() {
        let parsed = parse_api_key_policies(r#"{"  spaced  ": {}}"#, 1).unwrap();
        assert_eq!(parsed.policies[0].key, "spaced");
        for key in ["none", "None", "  NONE  "] {
            let text = format!(r#"{{"{key}": {{}}}}"#);
            assert_eq!(
                parse_api_key_policies(&text, 1).unwrap_err(),
                AuthError::UnusableKey { entry: 1 }
            );
        }
    }

    #[test]
    fn zero_reserved_capacity_is_accepted_and_negative_zero_is_zero() {
        let parsed = parse_api_key_policies(
            r#"{"a": {"reserved_capacity": 0}, "b": {"reserved_capacity": -0}}"#,
            1,
        )
        .unwrap();
        assert_eq!(parsed.policies[0].reserved_capacity, 0);
        assert_eq!(parsed.policies[1].reserved_capacity, 0);
        assert!(
            parse_api_key_policies(r#"{"a": {"reserved_capacity": -0}}"#, 1)
                .unwrap()
                .warnings
                .is_empty()
        );
    }
}
