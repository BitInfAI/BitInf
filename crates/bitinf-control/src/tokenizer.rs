//! Byte-level BPE tokenizer for Upstream tokenizer directories.
//!
//! The reference is Upstream `4f07a6b18`, `terminal/tools/upstream_tokenizer.py`.  This
//! slice ports its data path and tokenizer core:
//!
//! * `vocab.json` (token -> contiguous id), `merges.txt` (one `left right` pair
//!   per line), and `token_type.json` (GGUF token types);
//! * the GPT-2 byte <-> printable-Unicode alphabet;
//! * rank-ordered BPE, the `qwen35` / `qwen4` / `qwen2`, `deepseek3` /
//!   `hy_v4`, `o200k` (including `inkling` / `inkling2`) and `ling32`
//!   pre-tokenizer splits, `ignore_merges`, NFC normalization, and lossless
//!   decode;
//! * literal CONTROL (type 3, only with `parse_special`) and USER_DEFINED
//!   (type 4, always) tokens, with longest-literal-first matching, plus
//!   [`Tokenizer::encode_with_plain`] character-span protection matching the
//!   reference `plain=` argument;
//! * typed load and encode errors, plus an explicit UNK fallback when a byte or
//!   BPE symbol is absent from the vocabulary;
//! * [`Tokenizer::control_tokens`] / `user_defined_tokens` /
//!   `special_token_literals` and [`Tokenizer::load_pack`] for local serve
//!   (the pack's `chat_template.jinja` is returned alongside the tokenizer).
//!
//! Extraction paths ported from the same reference:
//!
//! * [`Tokenizer::from_gguf_file`] / [`Tokenizer::from_gguf`] read the existing
//!   GGUF parser's `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`,
//!   `tokenizer.ggml.token_type`, `tokenizer.ggml.pre`, and every
//!   `tokenizer.ggml.*_token_id` scalar into a [`Tokenizer`];
//! * [`Tokenizer::extract_gguf`] / [`Tokenizer::extract_hf`] write the pack's
//!   `vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, and
//!   optional `chat_template.jinja` under `<out_dir>/tokenizer/`;
//! * [`Tokenizer::from_hf`] loads a Hugging Face BPE `tokenizer.json` (vocab,
//!   string/pair merges, `added_tokens`, `model.ignore_merges`, and the
//!   `tokenizer_config.json` EOS fallback). A non-empty `pre` overrides the
//!   family; an empty `pre` (or [`Tokenizer::from_hf_auto`]) infers the known
//!   split from the HF `pre_tokenizer` section. The HF `normalizer` object /
//!   string is parsed for NFC (`{"type":"NFC"}` or `"nfc"`).
//!
//! Scope gaps relative to the baseline module are deliberate and reported by
//! typed errors instead of silently using a different rule. Supported
//! pre-tokenizers are `qwen35`, `qwen4`, `qwen2`, `deepseek3` (and
//! `deepseek*`), `hy_v4`, `o200k` / `o200k_base` / `gpt-4o` / `inkling` /
//! `inkling2`, and `ling32`; unknown names return `UnknownPreTokenizer`. NFC
//! is supported with full Unicode 16.0.0 data; other HF normalizer types
//! return typed errors. The HF regex is not executed: the family is inferred
//! by matching the known pattern shapes, so a rewritten regex may require an
//! explicit `pre`. [`PromptEncoder`] ports the incremental prompt cache
//! (bounds-aware special-boundary reuse, `keep`, `store=false`, `forget`);
//! per-piece BPE memoization caches are still not kept.

use crate::gguf::{GgufError, GgufFile};
use regex::Regex;
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock};

/// Special-token mark points returned by [`Tokenizer::encode_marked`]:
/// `(end character offset, ids emitted so far)`.
pub type EncodeMarks = Vec<(usize, usize)>;

/// GGUF token type for the unknown token.
pub const TOKEN_TYPE_UNKNOWN: i64 = 2;
/// GGUF token type for CONTROL literals, matched only with `parse_special`.
pub const TOKEN_TYPE_CONTROL: i64 = 3;
/// GGUF token type for USER_DEFINED literals, matched with or without `parse_special`.
pub const TOKEN_TYPE_USER_DEFINED: i64 = 4;

/// The qwen35 pre-tokenizer regex, shipped into pack `tokenizer.json` as
/// `pre_pattern` (transcribed from Upstream `terminal/tools/upstream_tokenizer.py`).
pub const QWEN35_PATTERN: &str = r#"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#;

/// The o200k / Inkling pre-tokenizer regex shipped into `pre_pattern` for
/// those families.
pub const O200K_PATTERN: &str = r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#;

/// The GPT-2 byte encoder for one byte: the 188 printable bytes map to
/// themselves and the other 68 map, in byte order, to U+0100..U+0143.
pub fn byte_to_unicode(byte: u8) -> char {
    let b = u32::from(byte);
    if (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b) {
        // All three ranges are valid Unicode scalar values.
        return char::from_u32(b).expect("printable byte is a scalar value");
    }
    let shifted = match b {
        0..=32 => b,
        127..=160 => b - 94,
        173 => 67,
        _ => unreachable!("every byte is either printable or in a shifted range"),
    };
    char::from_u32(256 + shifted).expect("GPT-2 shifted byte is a scalar value")
}

/// Inverse of [`byte_to_unicode`].  Characters outside the 256-character
/// GPT-2 alphabet return `None`.
pub fn unicode_to_byte(ch: char) -> Option<u8> {
    let c = ch as u32;
    if (0x21..=0x7e).contains(&c) || (0xa1..=0xac).contains(&c) || (0xae..=0xff).contains(&c) {
        return Some(c as u8);
    }
    if (0x100..=0x143).contains(&c) {
        let n = c - 256;
        let byte = if n <= 32 {
            n
        } else if n <= 66 {
            n + 94
        } else {
            173
        };
        return Some(byte as u8);
    }
    None
}

/// The complete 256-entry GPT-2 byte alphabet, indexed by byte value.
pub fn bytes_to_unicode() -> [char; 256] {
    std::array::from_fn(|b| byte_to_unicode(b as u8))
}

/// Options carried by a pack's `tokenizer.json` (or supplied by a caller
/// building a tokenizer from in-memory parts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerOptions {
    /// Upstream pre-tokenizer name. Empty means `qwen35`, as in the reference.
    pub pre: String,
    /// Named special ids from GGUF / the pack. Encoding itself discovers
    /// literals from `token_type.json`; these ids are kept for callers.
    pub special_ids: BTreeMap<String, u32>,
    /// Optional text normalizer. Only absent/empty is implemented in this slice.
    pub normalizer: Option<String>,
    /// Explicit fallback for symbols absent from the vocabulary.
    pub unknown_token_id: Option<u32>,
}

impl Default for TokenizerOptions {
    fn default() -> Self {
        Self {
            pre: "qwen35".to_string(),
            special_ids: BTreeMap::new(),
            normalizer: None,
            unknown_token_id: None,
        }
    }
}

/// Typed failures from loading, validating, encoding or decoding a tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    Io {
        path: String,
        message: String,
    },
    InvalidJson {
        path: String,
        message: String,
    },
    InvalidVocab {
        message: String,
    },
    DuplicateToken {
        token: String,
    },
    NonContiguousVocabIds {
        expected: u32,
        found: u32,
    },
    InvalidTokenTypes {
        message: String,
    },
    TokenTypesLength {
        tokens: usize,
        types: usize,
    },
    MergeNotPair {
        index: usize,
        merge: String,
    },
    MergeTokenOutsideVocab {
        index: usize,
        merge: String,
        token: String,
    },
    InvalidConfig {
        message: String,
    },
    UnknownPreTokenizer(String),
    UnsupportedPreTokenizer {
        name: String,
        reason: String,
    },
    InvalidNormalizer(String),
    UnsupportedNormalizer(String),
    InvalidSpecialToken {
        index: usize,
    },
    InvalidUnknownToken {
        id: u32,
        vocab_size: usize,
    },
    UnknownToken {
        token: String,
    },
    UnknownTokenId {
        id: u32,
        vocab_size: usize,
    },
    TokenOutsideByteAlphabet {
        id: u32,
        ch: char,
    },
    InvalidUtf8 {
        message: String,
    },
    MissingGgufTokenizer {
        keys: Vec<String>,
    },
    UnsupportedTokenizerModel {
        model: Option<String>,
    },
    InvalidTokenizerJson {
        message: String,
    },
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "cannot read tokenizer file {path}: {message}"),
            Self::InvalidJson { path, message } => {
                write!(f, "tokenizer file {path} is not valid JSON: {message}")
            }
            Self::InvalidVocab { message } => write!(f, "invalid tokenizer vocabulary: {message}"),
            Self::DuplicateToken { token } => {
                write!(f, "vocabulary has duplicate token {token:?}")
            }
            Self::NonContiguousVocabIds { expected, found } => write!(
                f,
                "vocabulary ids must be unique and contiguous from 0: expected {expected}, found {found}"
            ),
            Self::InvalidTokenTypes { message } => {
                write!(f, "invalid token_type.json: {message}")
            }
            Self::TokenTypesLength { tokens, types } => write!(
                f,
                "token_type.json has {types} entries for {tokens} vocabulary tokens"
            ),
            Self::MergeNotPair { index, merge } => {
                write!(f, "merge {index} is not a pair: {merge:?}")
            }
            Self::MergeTokenOutsideVocab {
                index,
                merge,
                token,
            } => write!(
                f,
                "merge {index} ({merge:?}) names token {token:?} outside the vocabulary"
            ),
            Self::InvalidConfig { message } => {
                write!(f, "invalid tokenizer.json configuration: {message}")
            }
            Self::UnknownPreTokenizer(name) => {
                write!(f, "unknown pre-tokenizer {name:?}")
            }
            Self::UnsupportedPreTokenizer { name, reason } => {
                write!(
                    f,
                    "pre-tokenizer {name:?} is not implemented in this slice: {reason}"
                )
            }
            Self::InvalidNormalizer(name) => {
                write!(f, "unsupported text normalizer {name:?}")
            }
            Self::UnsupportedNormalizer(name) => {
                write!(f, "text normalizer {name:?} is not implemented in this slice")
            }
            Self::InvalidSpecialToken { index } => {
                write!(f, "special token at index {index} is empty")
            }
            Self::InvalidUnknownToken { id, vocab_size } => write!(
                f,
                "unknown-token id {id} is outside the vocabulary ({vocab_size} tokens)"
            ),
            Self::UnknownToken { token } => write!(
                f,
                "BPE produced a token outside the vocabulary and no unknown token is configured: {token:?}"
            ),
            Self::UnknownTokenId { id, vocab_size } => {
                write!(f, "token id {id} is outside the vocabulary ({vocab_size} tokens)")
            }
            Self::TokenOutsideByteAlphabet { id, ch } => write!(
                f,
                "token {id} contains character U+{:04X}, outside the GPT-2 byte alphabet",
                *ch as u32
            ),
            Self::InvalidUtf8 { message } => {
                write!(f, "decoded token bytes are not valid UTF-8: {message}")
            }
            Self::MissingGgufTokenizer { keys } => write!(
                f,
                "GGUF is missing {}; it does not carry a tokenizer",
                keys.join(", ")
            ),
            Self::UnsupportedTokenizerModel { model } => match model {
                Some(model) => write!(
                    f,
                    "expected a byte-level BPE tokenizer (model 'gpt2'), got {model:?}"
                ),
                None => write!(
                    f,
                    "expected a byte-level BPE tokenizer (model 'gpt2'), got no tokenizer.ggml.model"
                ),
            },
            Self::InvalidTokenizerJson { message } => {
                write!(f, "invalid tokenizer.json: {message}")
            }
        }
    }
}

impl std::error::Error for TokenizerError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokenizerKind {
    Qwen35,
    Qwen2,
    Deepseek3,
    O200k,
    Ling32,
}

fn pre_tokenizer_kind(pre: &str) -> Result<(PreTokenizerKind, bool), TokenizerError> {
    let name = if pre.is_empty() { "qwen35" } else { pre };
    match name {
        "qwen35" => Ok((PreTokenizerKind::Qwen35, false)),
        "qwen4" => Ok((PreTokenizerKind::Qwen35, true)),
        "qwen2" => Ok((PreTokenizerKind::Qwen2, false)),
        "ling32" => Ok((PreTokenizerKind::Ling32, false)),
        "deepseek3" | "hy_v4" => Ok((PreTokenizerKind::Deepseek3, false)),
        "o200k" | "o200k_base" | "gpt-4o" | "inkling" | "inkling2" => {
            Ok((PreTokenizerKind::O200k, true))
        }
        other if other.starts_with("deepseek") => Ok((PreTokenizerKind::Deepseek3, false)),
        other => Err(TokenizerError::UnknownPreTokenizer(other.to_string())),
    }
}

/// The files written by [`Tokenizer::extract_gguf`] / [`Tokenizer::extract_hf`],
/// mirroring the dictionary returned by Upstream's `extract()` / `extract_hf()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedTokenizer {
    /// The created `<out_dir>/tokenizer` directory.
    pub tokenizer_dir: PathBuf,
    /// Always `"gpt2"` for this byte-level BPE implementation.
    pub model: String,
    /// Pre-tokenizer name recorded in the pack's `tokenizer.json`.
    pub pre: String,
    /// Number of vocabulary tokens.
    pub vocab_size: usize,
    /// Number of distinct merge pairs (duplicates collapse by later rank).
    pub n_merges: usize,
    /// Named special ids copied from GGUF metadata or the caller.
    pub special_ids: BTreeMap<String, u32>,
    /// Always `false`, matching Upstream's extractors.
    pub add_bos_token: bool,
    /// Whether whole pieces are looked up before BPE (`qwen4` / `ignore_merges`).
    pub ignore_merges: bool,
    /// Whether a `chat_template.jinja` file was written.
    pub chat_template: bool,
}

/// A tokenizer pack loaded from a Upstream tokenizer directory, including the
/// optional `chat_template.jinja` used by local serve. Control-token literals
/// are available from [`Tokenizer::control_tokens`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerPack {
    pub tokenizer: Tokenizer,
    pub chat_template: Option<String>,
}

/// A validated byte-level BPE tokenizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<i64>,
    ids: HashMap<String, u32>,
    /// ranks[left][right] = merge rank (its line index in merges.txt).
    ranks: HashMap<String, HashMap<String, u32>>,
    pre: String,
    kind: PreTokenizerKind,
    ignore_merges: bool,
    normalizer: Option<String>,
    nfc: bool,
    special_ids: BTreeMap<String, u32>,
    special_tokens: HashMap<String, u32>,
    specials_all: Vec<(String, u32)>,
    specials_always: Vec<(String, u32)>,
    unknown_token_id: Option<u32>,
}

impl Tokenizer {
    /// Build and validate a tokenizer from its three in-memory components.
    ///
    /// This mirrors `Tokenizer(tokens, merges, token_types, pre, special_ids)`
    /// in the Upstream reference. `token_types` may be empty; otherwise it must
    /// have one entry per token.
    pub fn new(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Vec<i64>,
        options: TokenizerOptions,
    ) -> Result<Self, TokenizerError> {
        if tokens.len() > u32::MAX as usize {
            return Err(TokenizerError::InvalidVocab {
                message: "more than u32::MAX tokens".to_string(),
            });
        }
        if !token_types.is_empty() && token_types.len() != tokens.len() {
            return Err(TokenizerError::TokenTypesLength {
                tokens: tokens.len(),
                types: token_types.len(),
            });
        }

        let (kind, ignore_merges) = pre_tokenizer_kind(&options.pre)?;
        match options.normalizer.as_deref() {
            None | Some("") => {}
            Some("nfc" | "NFC") => {}
            Some(other) => return Err(TokenizerError::InvalidNormalizer(other.to_string())),
        }

        let mut ids = HashMap::with_capacity(tokens.len());
        for (index, token) in tokens.iter().enumerate() {
            let id = index as u32;
            if ids.insert(token.clone(), id).is_some() {
                return Err(TokenizerError::DuplicateToken {
                    token: token.clone(),
                });
            }
        }

        let mut ranks: HashMap<String, HashMap<String, u32>> = HashMap::new();
        for (index, merge) in merges.iter().enumerate() {
            let parts: Vec<&str> = merge.split(' ').collect();
            if parts.len() != 2 {
                return Err(TokenizerError::MergeNotPair {
                    index,
                    merge: merge.clone(),
                });
            }
            let (left, right) = (parts[0], parts[1]);
            for part in [left, right] {
                if !ids.contains_key(part) {
                    return Err(TokenizerError::MergeTokenOutsideVocab {
                        index,
                        merge: merge.clone(),
                        token: part.to_string(),
                    });
                }
            }
            let rank = u32::try_from(index).map_err(|_| TokenizerError::MergeNotPair {
                index,
                merge: merge.clone(),
            })?;
            // Like the reference dict assignment, a repeated pair takes the
            // later line's rank.
            ranks
                .entry(left.to_string())
                .or_default()
                .insert(right.to_string(), rank);
        }

        let mut special_tokens = HashMap::new();
        for (index, ty) in token_types.iter().enumerate() {
            if *ty == TOKEN_TYPE_CONTROL || *ty == TOKEN_TYPE_USER_DEFINED {
                if tokens[index].is_empty() {
                    return Err(TokenizerError::InvalidSpecialToken { index });
                }
                special_tokens.insert(tokens[index].clone(), index as u32);
            }
        }
        let mut specials_all: Vec<(String, u32)> = special_tokens
            .iter()
            .map(|(token, id)| (token.clone(), *id))
            .collect();
        // Stable sort: equal lengths retain token order, matching the
        // reference's `sorted(..., key=len, reverse=True)`.
        specials_all.sort_by_key(|(literal, _)| Reverse(literal.len()));
        let specials_always: Vec<(String, u32)> = specials_all
            .iter()
            .filter(|(_, id)| token_types[*id as usize] == TOKEN_TYPE_USER_DEFINED)
            .cloned()
            .collect();

        let mut special_ids = options.special_ids;
        if options.pre == "hy_v4" {
            for name in ["bos", "eos", "padding"] {
                let qualified = format!("tokenizer.ggml.{name}_token_id");
                if let Some(value) = special_ids.get(&qualified).copied() {
                    special_ids.entry(name.to_string()).or_insert(value);
                }
            }
        }
        let unknown_from_ids = special_ids
            .iter()
            .find(|(name, _)| {
                let lower = name.to_ascii_lowercase();
                lower == "unk"
                    || lower == "unknown"
                    || lower == "unk_token_id"
                    || lower.ends_with(".unknown_token_id")
                    || lower.ends_with(".unk_token_id")
                    || lower.ends_with("_unk_token_id")
            })
            .map(|(_, id)| *id);
        let unknown_from_types = token_types
            .iter()
            .position(|ty| *ty == TOKEN_TYPE_UNKNOWN)
            .map(|index| index as u32);
        let unknown_token_id = options
            .unknown_token_id
            .or(unknown_from_ids)
            .or(unknown_from_types);
        if let Some(id) = unknown_token_id {
            if id as usize >= tokens.len() {
                return Err(TokenizerError::InvalidUnknownToken {
                    id,
                    vocab_size: tokens.len(),
                });
            }
        }

        let nfc = matches!(options.normalizer.as_deref(), Some("nfc" | "NFC"));
        Ok(Self {
            tokens,
            token_types,
            ids,
            ranks,
            pre: options.pre,
            kind,
            ignore_merges,
            normalizer: options.normalizer,
            nfc,
            special_ids,
            special_tokens,
            specials_all,
            specials_always,
            unknown_token_id,
        })
    }

    /// Load a Upstream tokenizer directory: `vocab.json`, `merges.txt`, and
    /// `token_type.json`. An optional `tokenizer.json` supplies `pre`,
    /// `special_ids`, and `normalizer`, exactly like the reference server.
    ///
    /// A full Hugging Face BPE `tokenizer.json` (with a `model` object,
    /// `type: "BPE"`, and `vocab`) is recognized first and loaded through
    /// [`Tokenizer::from_hf`] with automatic pre-tokenizer/normalizer
    /// inference; this supports official Qwen2.5-style tokenizer directories
    /// that ship `tokenizer.json`, `tokenizer_config.json`, `vocab.json` and
    /// `merges.txt` without `token_type.json`. Otherwise the pack files are
    /// read and missing/malformed optional `tokenizer.json` is ignored (the
    /// server's `except (OSError, ValueError)` behavior). The three required
    /// pack files are strict and produce typed errors.
    pub fn from_dir<P: AsRef<Path>>(dir: P) -> Result<Self, TokenizerError> {
        let dir = dir.as_ref();
        let config_path = dir.join("tokenizer.json");
        if let Ok(text) = fs::read_to_string(&config_path) {
            if let Ok(config) = serde_json::from_str::<Value>(&text) {
                let is_hf_bpe =
                    config
                        .get("model")
                        .and_then(Value::as_object)
                        .is_some_and(|model| {
                            model.get("type").and_then(Value::as_str) == Some("BPE")
                                && model.get("vocab").is_some()
                        });
                if is_hf_bpe {
                    return Self::from_hf(&config_path, "", BTreeMap::new());
                }
            }
        }
        let vocab_path = dir.join("vocab.json");
        let vocab_text = read_text(&vocab_path)?;
        let vocab: Value =
            serde_json::from_str(&vocab_text).map_err(|err| TokenizerError::InvalidJson {
                path: vocab_path.display().to_string(),
                message: err.to_string(),
            })?;
        let map = vocab
            .as_object()
            .ok_or_else(|| TokenizerError::InvalidVocab {
                message: "vocab.json must be a JSON object mapping tokens to ids".to_string(),
            })?;
        let mut entries = Vec::with_capacity(map.len());
        for (token, raw_id) in map {
            let id = raw_id
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| TokenizerError::InvalidVocab {
                    message: format!("token {token:?} does not have a non-negative 32-bit id"),
                })?;
            entries.push((id, token.clone()));
        }
        entries.sort_by_key(|(id, _)| *id);
        for (expected, (found, _)) in entries.iter().enumerate() {
            if *found != expected as u32 {
                return Err(TokenizerError::NonContiguousVocabIds {
                    expected: expected as u32,
                    found: *found,
                });
            }
        }
        let tokens: Vec<String> = entries.into_iter().map(|(_, token)| token).collect();

        let merges_path = dir.join("merges.txt");
        let merges_text = read_text(&merges_path)?;
        // The pack writes one pair per line without a trailing newline. Accept
        // the usual terminal line ending as well; inner empty lines stay
        // invalid pairs rather than being silently dropped.
        let merges: Vec<String> = merges_text
            .strip_suffix("\r\n")
            .or_else(|| merges_text.strip_suffix('\n'))
            .unwrap_or(&merges_text)
            .lines()
            .map(str::to_string)
            .collect();

        let types_path = dir.join("token_type.json");
        let types_text = read_text(&types_path)?;
        let types_value: Value =
            serde_json::from_str(&types_text).map_err(|err| TokenizerError::InvalidJson {
                path: types_path.display().to_string(),
                message: err.to_string(),
            })?;
        let mut token_types = Vec::new();
        if let Some(types_array) = types_value.as_array() {
            token_types.reserve(types_array.len());
            for value in types_array {
                let ty = value
                    .as_i64()
                    .ok_or_else(|| TokenizerError::InvalidTokenTypes {
                        message: format!("token type {value} is not an integer"),
                    })?;
                token_types.push(ty);
            }
        } else if !types_value.is_null() {
            return Err(TokenizerError::InvalidTokenTypes {
                message: "token_type.json must be a JSON array of integers or null".to_string(),
            });
        }

        let mut options = TokenizerOptions::default();
        // Optional configuration, matching serve/server.py's tolerant read.
        if let Ok(text) = fs::read_to_string(dir.join("tokenizer.json")) {
            if let Ok(config) = serde_json::from_str::<Value>(&text) {
                if let Some(obj) = config.as_object() {
                    match obj.get("pre") {
                        None | Some(Value::Null) => {}
                        Some(Value::String(pre)) => options.pre = pre.clone(),
                        Some(_) => {
                            return Err(TokenizerError::InvalidConfig {
                                message: "pre must be a string".to_string(),
                            });
                        }
                    }
                    match obj.get("normalizer") {
                        None | Some(Value::Null) => {}
                        Some(Value::String(normalizer)) => {
                            options.normalizer = Some(normalizer.clone())
                        }
                        Some(_) => {
                            return Err(TokenizerError::InvalidConfig {
                                message: "normalizer must be a string or null".to_string(),
                            });
                        }
                    }
                    if let Some(specials) = obj.get("special_ids") {
                        if !specials.is_null() {
                            let specials = specials.as_object().ok_or_else(|| {
                                TokenizerError::InvalidConfig {
                                    message: "special_ids must be an object".to_string(),
                                }
                            })?;
                            for (name, raw_id) in specials {
                                let id = raw_id
                                    .as_u64()
                                    .and_then(|id| u32::try_from(id).ok())
                                    .ok_or_else(|| TokenizerError::InvalidConfig {
                                        message: format!(
                                            "special_ids.{name} must be a non-negative integer"
                                        ),
                                    })?;
                                options.special_ids.insert(name.clone(), id);
                            }
                        }
                    }
                    if let Some(raw_id) = obj.get("unk_token_id") {
                        if !raw_id.is_null() {
                            let id = raw_id
                                .as_u64()
                                .and_then(|id| u32::try_from(id).ok())
                                .ok_or_else(|| TokenizerError::InvalidConfig {
                                    message: "unk_token_id must be a non-negative integer"
                                        .to_string(),
                                })?;
                            options.unknown_token_id = Some(id);
                        }
                    } else if let Some(raw_token) = obj.get("unk_token") {
                        let content = raw_token.as_str().or_else(|| {
                            raw_token
                                .as_object()
                                .and_then(|token| token.get("content"))
                                .and_then(Value::as_str)
                        });
                        if let Some(content) = content {
                            options.unknown_token_id = tokens
                                .iter()
                                .position(|token| token == content)
                                .map(|index| index as u32);
                        }
                    }
                }
            }
        }

        Self::new(tokens, merges, token_types, options)
    }

    /// Alias for [`Tokenizer::from_dir`].
    pub fn load<P: AsRef<Path>>(dir: P) -> Result<Self, TokenizerError> {
        Self::from_dir(dir)
    }

    /// Load a tokenizer directory and its optional `chat_template.jinja`,
    /// mirroring what Upstream serve reads at startup (falling back to the
    /// embedded default template happens in `bitinf-serve`).
    pub fn load_pack<P: AsRef<Path>>(dir: P) -> Result<TokenizerPack, TokenizerError> {
        let dir = dir.as_ref();
        let tokenizer = Self::from_dir(dir)?;
        let template_path = dir.join("chat_template.jinja");
        let chat_template = if template_path.is_file() {
            Some(read_text(&template_path)?)
        } else {
            None
        };
        Ok(TokenizerPack {
            tokenizer,
            chat_template,
        })
    }

    /// Build a tokenizer from an already-parsed GGUF header.
    ///
    /// This ports `Tokenizer.from_gguf` from Upstream: the header's
    /// `tokenizer.ggml.tokens`, `tokenizer.ggml.merges` and optional
    /// `tokenizer.ggml.token_type` arrays plus every
    /// `tokenizer.ggml.*_token_id` scalar become the tokenizer. The model must
    /// be `"gpt2"` (byte-level BPE); the pre-tokenizer name defaults to
    /// `"qwen35"` when the metadata omits it. Unsupported pre-tokenizer names
    /// fail through [`Tokenizer::new`], never by falling back to another
    /// family's rule.
    pub fn from_gguf_file(file: &GgufFile) -> Result<Self, TokenizerError> {
        let mut missing = Vec::new();
        if file.tokens().is_none() {
            missing.push("tokenizer.ggml.tokens".to_string());
        }
        if file.merges().is_none() {
            missing.push("tokenizer.ggml.merges".to_string());
        }
        if !missing.is_empty() {
            return Err(TokenizerError::MissingGgufTokenizer { keys: missing });
        }
        if file.tokenizer_model() != Some("gpt2") {
            return Err(TokenizerError::UnsupportedTokenizerModel {
                model: file.tokenizer_model().map(str::to_string),
            });
        }
        let tokens = file.tokens().expect("checked above").to_vec();
        let merges = file.merges().expect("checked above").to_vec();
        let token_types = match file.get_array("tokenizer.ggml.token_type") {
            None => Vec::new(),
            Some(array) => array
                .as_i64s()
                .ok_or_else(|| TokenizerError::InvalidTokenTypes {
                    message: "tokenizer.ggml.token_type must be an integer array".to_string(),
                })?,
        };
        let mut special_ids = BTreeMap::new();
        for (key, value) in &file.metadata {
            if key.starts_with("tokenizer.ggml.") && key.ends_with("_token_id") {
                let id = value
                    .as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| TokenizerError::InvalidConfig {
                        message: format!("{key} must be a non-negative 32-bit integer"),
                    })?;
                special_ids.insert(key.clone(), id);
            }
        }
        let pre = match file.get("tokenizer.ggml.pre") {
            None => "qwen35".to_string(),
            Some(value) => value
                .as_str()
                .ok_or_else(|| TokenizerError::InvalidConfig {
                    message: "tokenizer.ggml.pre must be a string".to_string(),
                })?
                .to_string(),
        };
        Self::new(
            tokens,
            merges,
            token_types,
            TokenizerOptions {
                pre,
                special_ids,
                normalizer: None,
                unknown_token_id: None,
            },
        )
    }

    /// Open a GGUF file's header and extract its tokenizer, without reading
    /// tensor payloads.
    pub fn from_gguf<P: AsRef<Path>>(gguf_path: P) -> Result<Self, TokenizerError> {
        let path = gguf_path.as_ref();
        let file = GgufFile::from_path(path).map_err(|err| gguf_tokenizer_error(path, err))?;
        Self::from_gguf_file(&file)
    }

    /// Load a Hugging Face `tokenizer.json` (or a directory containing it) for
    /// a supported pre-tokenizer family.
    ///
    /// This ports `Tokenizer.from_hf` from Upstream: the BPE `model.vocab`,
    /// `model.merges` (strings or two-element arrays), `model.ignore_merges`
    /// and `added_tokens` are read. Special added tokens get type 3 and
    /// non-special added tokens type 4; all other tokens default to type 1.
    /// When `pre` is non-empty it is used as given (the reference's explicit
    /// override). An empty `pre` infers the family from the HF
    /// `pre_tokenizer` section for the patterns this port knows
    /// (`qwen35`/`qwen4`, `qwen2`, `deepseek*`, `o200k`/`inkling2`,
    /// `ling32`), defaulting to `qwen35` when no split pattern is present.
    /// The HF `normalizer` object/string is parsed for NFC; any other
    /// normalizer returns [`TokenizerError::InvalidNormalizer`].
    ///
    /// When `special_ids` is empty and a sibling `tokenizer_config.json`
    /// names an `eos_token` present in the vocabulary, the reference's
    /// `tokenizer.ggml.eos_token_id` entry is added.
    pub fn from_hf<P: AsRef<Path>>(
        tokenizer_json: P,
        pre: &str,
        special_ids: BTreeMap<String, u32>,
    ) -> Result<Self, TokenizerError> {
        let mut path = tokenizer_json.as_ref().to_path_buf();
        if path.is_dir() {
            path = path.join("tokenizer.json");
        }
        let text = read_text(&path)?;
        let root: Value =
            serde_json::from_str(&text).map_err(|err| TokenizerError::InvalidJson {
                path: path.display().to_string(),
                message: err.to_string(),
            })?;
        let model = root
            .get("model")
            .and_then(Value::as_object)
            .ok_or_else(|| TokenizerError::InvalidTokenizerJson {
                message: "tokenizer.json is missing the BPE model object".to_string(),
            })?;
        let model_type = model
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if model_type != "BPE" {
            return Err(TokenizerError::InvalidTokenizerJson {
                message: format!("expected a BPE tokenizer.json, got {model_type:?}"),
            });
        }
        let vocab = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| TokenizerError::InvalidTokenizerJson {
                message: "tokenizer.json model.vocab must be an object".to_string(),
            })?;
        let mut ids: HashMap<String, u32> = HashMap::with_capacity(vocab.len());
        for (token, raw_id) in vocab {
            let id = raw_id
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| TokenizerError::InvalidTokenizerJson {
                    message: format!(
                        "vocab token {token:?} does not have a non-negative 32-bit id"
                    ),
                })?;
            ids.insert(token.clone(), id);
        }
        let mut types_by_id: HashMap<u32, i64> = HashMap::new();
        if let Some(added) = root.get("added_tokens") {
            let added = added
                .as_array()
                .ok_or_else(|| TokenizerError::InvalidTokenizerJson {
                    message: "added_tokens must be an array".to_string(),
                })?;
            for (index, token) in added.iter().enumerate() {
                let content = token
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| TokenizerError::InvalidTokenizerJson {
                        message: format!("added_tokens[{index}].content must be a string"),
                    })?;
                let id = token
                    .get("id")
                    .and_then(Value::as_u64)
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| TokenizerError::InvalidTokenizerJson {
                        message: format!(
                            "added_tokens[{index}].id must be a non-negative 32-bit integer"
                        ),
                    })?;
                ids.insert(content.to_string(), id);
                let special = token
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                types_by_id.insert(
                    id,
                    if special {
                        TOKEN_TYPE_CONTROL
                    } else {
                        TOKEN_TYPE_USER_DEFINED
                    },
                );
            }
        }
        let max_id =
            ids.values()
                .copied()
                .max()
                .ok_or_else(|| TokenizerError::InvalidTokenizerJson {
                    message: "tokenizer.json model.vocab is empty".to_string(),
                })?;
        let mut tokens: Vec<Option<String>> = vec![None; max_id as usize + 1];
        for (token, id) in &ids {
            tokens[*id as usize] = Some(token.clone());
        }
        if let Some(first) = tokens.iter().position(Option::is_none) {
            let holes = tokens.iter().filter(|token| token.is_none()).count();
            return Err(TokenizerError::InvalidTokenizerJson {
                message: format!(
                    "tokenizer.json leaves {holes} ids without a token (first {first})"
                ),
            });
        }
        let tokens: Vec<String> = tokens.into_iter().flatten().collect();
        let merges = model
            .get("merges")
            .and_then(Value::as_array)
            .ok_or_else(|| TokenizerError::InvalidTokenizerJson {
                message: "tokenizer.json model.merges must be an array".to_string(),
            })?
            .iter()
            .enumerate()
            .map(|(index, merge)| match merge {
                Value::String(merge) => Ok(merge.clone()),
                Value::Array(parts) => {
                    let parts: Option<Vec<&str>> = parts.iter().map(Value::as_str).collect();
                    let parts = parts.ok_or_else(|| TokenizerError::InvalidTokenizerJson {
                        message: format!("model.merges[{index}] must contain only strings"),
                    })?;
                    Ok(parts.join(" "))
                }
                _ => Err(TokenizerError::InvalidTokenizerJson {
                    message: format!("model.merges[{index}] must be a string or pair array"),
                }),
            })
            .collect::<Result<Vec<String>, _>>()?;
        let mut special_ids = special_ids;
        let tokenizer_config = path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("tokenizer_config.json");
        if special_ids.is_empty() && tokenizer_config.is_file() {
            if let Ok(text) = fs::read_to_string(&tokenizer_config) {
                if let Ok(config) = serde_json::from_str::<Value>(&text) {
                    let eos = match config.get("eos_token") {
                        Some(Value::String(content)) => Some(content.as_str()),
                        Some(Value::Object(token)) => token.get("content").and_then(Value::as_str),
                        _ => None,
                    };
                    if let Some(eos) = eos {
                        if let Some(id) = ids.get(eos) {
                            special_ids.insert("tokenizer.ggml.eos_token_id".to_string(), *id);
                        }
                    }
                }
            }
        }
        let inferred_pre = infer_hf_pre_tokenizer(&root);
        let resolved_pre = if pre.is_empty() {
            inferred_pre.unwrap_or_else(|| "qwen35".to_string())
        } else {
            pre.to_string()
        };
        let normalizer = hf_normalizer(&root)?;
        let token_types: Vec<i64> = (0..tokens.len())
            .map(|index| types_by_id.get(&(index as u32)).copied().unwrap_or(1))
            .collect();
        let mut tokenizer = Self::new(
            tokens,
            merges,
            token_types,
            TokenizerOptions {
                pre: resolved_pre,
                special_ids,
                normalizer,
                unknown_token_id: None,
            },
        )?;
        if model.get("ignore_merges").and_then(Value::as_bool) == Some(true) {
            tokenizer.ignore_merges = true;
        }
        Ok(tokenizer)
    }

    /// Load a Hugging Face `tokenizer.json` and infer both the
    /// pre-tokenizer family and the normalizer from its own sections.
    pub fn from_hf_auto<P: AsRef<Path>>(
        tokenizer_json: P,
        special_ids: BTreeMap<String, u32>,
    ) -> Result<Self, TokenizerError> {
        Self::from_hf(tokenizer_json, "", special_ids)
    }

    /// Extract a GGUF tokenizer into `<out_dir>/tokenizer/` as `vocab.json`,
    /// `merges.txt`, `token_type.json`, `tokenizer.json`, and (when present)
    /// `chat_template.jinja`, mirroring Upstream's `extract()`.
    pub fn extract_gguf<P: AsRef<Path>, Q: AsRef<Path>>(
        gguf_path: P,
        out_dir: Q,
    ) -> Result<ExtractedTokenizer, TokenizerError> {
        let path = gguf_path.as_ref();
        let file = GgufFile::from_path(path).map_err(|err| gguf_tokenizer_error(path, err))?;
        let tokenizer = Self::from_gguf_file(&file)?;
        let out = out_dir.as_ref().join("tokenizer");
        tokenizer.write_pack(&out, file.chat_template())
    }

    /// Extract a Hugging Face tokenizer directory (`tokenizer.json` plus an
    /// optional `chat_template.jinja`) into `<out_dir>/tokenizer/`, for the
    /// caller-supplied supported pre-tokenizer family. Mirrors Upstream's
    /// `extract_hf()`.
    pub fn extract_hf<P: AsRef<Path>, Q: AsRef<Path>>(
        model_dir: P,
        out_dir: Q,
        pre: &str,
        special_ids: BTreeMap<String, u32>,
    ) -> Result<ExtractedTokenizer, TokenizerError> {
        let source = model_dir.as_ref();
        let tokenizer = Self::from_hf(source.join("tokenizer.json"), pre, special_ids)?;
        let template_path = source.join("chat_template.jinja");
        let template = if template_path.is_file() {
            Some(read_text(&template_path)?)
        } else {
            None
        };
        let out = out_dir.as_ref().join("tokenizer");
        tokenizer.write_pack(&out, template.as_deref())
    }

    /// Write this tokenizer's pack files into `dir`. The caller decides
    /// whether `dir` is `<out_dir>/tokenizer`.
    fn write_pack(
        &self,
        dir: &Path,
        chat_template: Option<&str>,
    ) -> Result<ExtractedTokenizer, TokenizerError> {
        fs::create_dir_all(dir).map_err(|err| TokenizerError::Io {
            path: dir.display().to_string(),
            message: err.to_string(),
        })?;
        let vocab: serde_json::Map<String, Value> = self
            .tokens
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), Value::from(id as u64)))
            .collect();
        write_text_json(&dir.join("vocab.json"), &Value::Object(vocab))?;
        write_bytes(&dir.join("merges.txt"), self.merges().join("\n").as_bytes())?;
        let types = if self.token_types.is_empty() {
            Value::Null
        } else {
            serde_json::to_value(&self.token_types).map_err(|err| TokenizerError::InvalidJson {
                path: dir.join("token_type.json").display().to_string(),
                message: err.to_string(),
            })?
        };
        write_text_json(&dir.join("token_type.json"), &types)?;
        let is_o200k = self.kind == PreTokenizerKind::O200k;
        let (pre_pattern, pre_pattern_source) = if is_o200k {
            (O200K_PATTERN, "o200k / Inkling-2-Mini pre_tokenizer")
        } else {
            (
                QWEN35_PATTERN,
                ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)",
            )
        };
        let config = json!({
            "model": "gpt2",
            "pre": self.pre,
            "vocab_size": self.tokens.len(),
            "n_merges": self.merge_count(),
            "special_ids": self.special_ids,
            "add_bos_token": false,
            "ignore_merges": self.ignore_merges,
            "pre_pattern": pre_pattern,
            "pre_pattern_source": pre_pattern_source,
            "normalizer": self.normalizer,
        });
        write_text_json(&dir.join("tokenizer.json"), &config)?;
        let template_written = match chat_template {
            Some(template) if !template.is_empty() => {
                write_bytes(&dir.join("chat_template.jinja"), template.as_bytes())?;
                true
            }
            Some(_) => false,
            None => false,
        };
        Ok(ExtractedTokenizer {
            tokenizer_dir: dir.to_path_buf(),
            model: "gpt2".to_string(),
            pre: self.pre.clone(),
            vocab_size: self.tokens.len(),
            n_merges: self.merge_count(),
            special_ids: self.special_ids.clone(),
            add_bos_token: false,
            ignore_merges: self.ignore_merges,
            chat_template: template_written,
        })
    }

    /// Number of vocabulary entries.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Tokens in id order.
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    /// Token types in id order; empty when the source had no type array.
    pub fn token_types(&self) -> &[i64] {
        &self.token_types
    }

    /// CONTROL-token literals (GGUF type 3) in id order. Serve uses these to
    /// protect their text inside user/tool messages (`literal_tags`).
    pub fn control_tokens(&self) -> Vec<String> {
        self.tokens
            .iter()
            .enumerate()
            .filter(|(index, _)| self.token_types.get(*index) == Some(&TOKEN_TYPE_CONTROL))
            .map(|(_, token)| token.clone())
            .collect()
    }

    /// USER_DEFINED-token literals (GGUF type 4) in id order.
    pub fn user_defined_tokens(&self) -> Vec<String> {
        self.tokens
            .iter()
            .enumerate()
            .filter(|(index, _)| self.token_types.get(*index) == Some(&TOKEN_TYPE_USER_DEFINED))
            .map(|(_, token)| token.clone())
            .collect()
    }

    /// All literal special tokens (types 3 and 4) in id order.
    pub fn special_token_literals(&self) -> Vec<String> {
        self.tokens
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                self.token_types
                    .get(*index)
                    .is_some_and(|ty| matches!(*ty, TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED))
            })
            .map(|(_, token)| token.clone())
            .collect()
    }

    /// The effective BPE merge rules in ascending rank order. Repeated pairs
    /// appear once, at the rank the reference assigns them (the last line).
    pub fn merges(&self) -> Vec<String> {
        let mut entries: Vec<(u32, &str, &str)> = self
            .ranks
            .iter()
            .flat_map(|(left, rights)| {
                rights
                    .iter()
                    .map(move |(right, rank)| (*rank, left.as_str(), right.as_str()))
            })
            .collect();
        entries.sort_by_key(|(rank, _, _)| *rank);
        entries
            .into_iter()
            .map(|(_, left, right)| format!("{left} {right}"))
            .collect()
    }

    /// Number of distinct merge pairs.
    pub fn merge_count(&self) -> usize {
        self.ranks.values().map(HashMap::len).sum()
    }

    /// The pre-tokenizer name exactly as configured.
    pub fn pre(&self) -> &str {
        &self.pre
    }

    /// Whether whole pre-tokenizer pieces are looked up before BPE (`qwen4`).
    pub fn ignore_merges(&self) -> bool {
        self.ignore_merges
    }

    /// The configured text normalizer (`"nfc"` for Ling-3.2), if any.
    pub fn normalizer(&self) -> Option<&str> {
        self.normalizer.as_deref()
    }

    /// Whether input text is NFC-normalized between special-token matches.
    pub fn normalizes_nfc(&self) -> bool {
        self.nfc
    }

    /// Named special ids supplied by the pack.
    pub fn special_ids(&self) -> &BTreeMap<String, u32> {
        &self.special_ids
    }

    /// Configured UNK fallback, if any.
    pub fn unknown_token_id(&self) -> Option<u32> {
        self.unknown_token_id
    }

    /// Look up an exact token string.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }

    /// Look up a token string by id.
    pub fn token(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// The id of a literal special token, including type 3 and type 4.
    pub fn special_token_id(&self, literal: &str) -> Option<u32> {
        self.special_tokens.get(literal).copied()
    }

    /// Encode UTF-8 text.
    ///
    /// Type-4 USER_DEFINED literals are always emitted as one token. Type-3
    /// CONTROL literals are emitted as one token only when `parse_special` is
    /// true; otherwise they go through the ordinary pre-tokenizer and BPE.
    ///
    /// The reference has no UNK fallback because its real vocabularies contain
    /// all 256 byte tokens. For smaller synthetic vocabularies this port emits
    /// the configured unknown id for each final BPE symbol absent from the
    /// vocabulary; with no unknown id it returns [`TokenizerError::UnknownToken`].
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>, TokenizerError> {
        self.encode_with_plain(text, parse_special, &[])
    }

    /// Encode text while treating `plain` character spans (Python string
    /// indices) as ordinary text: a special-token literal whose match starts
    /// inside one of them is not emitted as a special id. This mirrors the
    /// reference `encode(text, parse_special, plain=spans)` path used after
    /// [`crate::tokenizer`] literal marks are restored (see Upstream's
    /// `unmark_think_literals`).
    pub fn encode_with_plain(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
    ) -> Result<Vec<u32>, TokenizerError> {
        self.encode_marked(text, parse_special, plain)
            .map(|(ids, _)| ids)
    }

    /// Encode and return `(ids, marks)` where every literal special-token match
    /// contributes `(end character offset in text, ids so far)`. This is the
    /// reference `encode_marked` used by [`PromptEncoder`] to resume at a
    /// special-token boundary.
    pub fn encode_marked(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
    ) -> Result<(Vec<u32>, EncodeMarks), TokenizerError> {
        let candidates = if parse_special {
            &self.specials_all
        } else {
            &self.specials_always
        };
        let byte_spans = plain_byte_spans(text, plain);
        let mut out = Vec::new();
        let mut marks = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let mut search_from = pos;
            let mut found = None;
            while search_from < text.len() {
                let rest = &text[search_from..];
                if let Some((start_rel, literal, id)) = self.find_special(rest, candidates) {
                    let start = search_from + start_rel;
                    if byte_spans
                        .iter()
                        .any(|(span_start, span_end)| *span_start <= start && start < *span_end)
                    {
                        search_from = start + literal.len();
                        continue;
                    }
                    found = Some((start, literal.len(), id));
                    break;
                }
                break;
            }
            match found {
                Some((start, literal_len, id)) => {
                    self.encode_plain(&text[pos..start], &mut out)?;
                    out.push(id);
                    pos = start + literal_len;
                    marks.push((text[..pos].chars().count(), out.len()));
                }
                None => {
                    self.encode_plain(&text[pos..], &mut out)?;
                    break;
                }
            }
        }
        Ok((out, marks))
    }

    /// Longest special-token literal in Python characters (default 1).
    pub fn max_special_len(&self) -> usize {
        self.special_tokens
            .keys()
            .map(|literal| literal.chars().count())
            .max()
            .unwrap_or(1)
    }

    /// Convenience form of `encode(text, false)`.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.encode(text, false)
    }

    /// Convenience form of `encode(text, true)`.
    pub fn encode_special(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.encode(text, true)
    }

    /// Return the leftmost special literal; at one start position the longest
    /// literal wins. This is the reference's escaped, longest-first alternation.
    fn find_special<'a>(
        &'a self,
        haystack: &str,
        candidates: &'a [(String, u32)],
    ) -> Option<(usize, &'a str, u32)> {
        let mut best: Option<(usize, &str, u32)> = None;
        for (literal, id) in candidates {
            if let Some(start) = haystack.find(literal.as_str()) {
                let better = match best {
                    None => true,
                    Some((best_start, best_literal, _)) => {
                        start < best_start
                            || (start == best_start && literal.len() > best_literal.len())
                    }
                };
                if better {
                    best = Some((start, literal.as_str(), *id));
                }
            }
        }
        best
    }

    /// Split ordinary text into pre-tokenizer pieces, before byte mapping.
    pub fn pretokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        match self.kind {
            PreTokenizerKind::Qwen35 => qwen_pretokenize(text, true),
            PreTokenizerKind::Qwen2 => qwen_pretokenize(text, false),
            PreTokenizerKind::Deepseek3 => deepseek3_pretokenize(text),
            PreTokenizerKind::O200k => regex_pretokenize(text, o200k_regex()),
            PreTokenizerKind::Ling32 => regex_pretokenize(text, ling32_regex()),
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<(), TokenizerError> {
        let normalized = self.nfc.then(|| nfc_normalize(text));
        for piece in self.pretokenize(normalized.as_deref().unwrap_or(text)) {
            let mapped: String = piece
                .as_bytes()
                .iter()
                .map(|byte| byte_to_unicode(*byte))
                .collect();
            if self.ignore_merges {
                if let Some(id) = self.ids.get(&mapped) {
                    out.push(*id);
                    continue;
                }
            }
            for token in self.bpe(&mapped) {
                if let Some(id) = self.ids.get(&token) {
                    out.push(*id);
                } else if let Some(id) = self.unknown_token_id {
                    out.push(id);
                } else {
                    return Err(TokenizerError::UnknownToken { token });
                }
            }
        }
        Ok(())
    }

    fn rank(&self, left: &str, right: &str) -> Option<u32> {
        self.ranks
            .get(left)
            .and_then(|next| next.get(right))
            .copied()
    }

    /// Rank-ordered BPE: lowest rank first, leftmost pair on a rank tie.
    fn bpe(&self, word: &str) -> Vec<String> {
        if word.chars().count() > 64 {
            return self.bpe_heap(word);
        }
        let mut parts: Vec<String> = word.chars().map(|ch| ch.to_string()).collect();
        while parts.len() > 1 {
            let mut best: Option<(usize, u32)> = None;
            for index in 0..parts.len() - 1 {
                if let Some(rank) = self.rank(&parts[index], &parts[index + 1]) {
                    if best.is_none_or(|(_, best_rank)| rank < best_rank) {
                        best = Some((index, rank));
                    }
                }
            }
            let Some((index, _)) = best else {
                break;
            };
            let right = parts.remove(index + 1);
            parts[index].push_str(&right);
        }
        parts
    }

    /// Linked-list + binary-heap form of [`Tokenizer::bpe`] for long pieces.
    /// Heap entries are validated against the current neighbours, so stale
    /// pairs are skipped. `(rank, position)` order is exactly the scan order.
    fn bpe_heap(&self, word: &str) -> Vec<String> {
        let mut parts: Vec<Option<String>> = word.chars().map(|ch| Some(ch.to_string())).collect();
        let n = parts.len();
        if n <= 1 {
            return parts.into_iter().flatten().collect();
        }
        let mut next: Vec<Option<usize>> = (0..n)
            .map(|index| (index + 1 < n).then_some(index + 1))
            .collect();
        let mut prev: Vec<Option<usize>> = (0..n).map(|index| index.checked_sub(1)).collect();
        let mut heap: BinaryHeap<Reverse<(u32, usize, String, String)>> = BinaryHeap::new();
        for index in 0..n - 1 {
            let left = parts[index].as_deref().expect("initial symbol");
            let right = parts[index + 1].as_deref().expect("initial symbol");
            if let Some(rank) = self.rank(left, right) {
                heap.push(Reverse((rank, index, left.to_string(), right.to_string())));
            }
        }
        while let Some(Reverse((_rank, index, left, right))) = heap.pop() {
            let Some(right_index) = next[index] else {
                continue;
            };
            if parts[index].as_deref() != Some(left.as_str())
                || parts[right_index].as_deref() != Some(right.as_str())
            {
                continue;
            }
            let merged = left + &right;
            parts[index] = Some(merged.clone());
            parts[right_index] = None;
            let after = next[right_index];
            next[index] = after;
            if let Some(after_index) = after {
                prev[after_index] = Some(index);
                if let Some(rank) = self.rank(&merged, parts[after_index].as_deref().unwrap()) {
                    heap.push(Reverse((
                        rank,
                        index,
                        merged.clone(),
                        parts[after_index].as_deref().unwrap().to_string(),
                    )));
                }
            }
            if let Some(before_index) = prev[index] {
                if let Some(rank) = self.rank(parts[before_index].as_deref().unwrap(), &merged) {
                    heap.push(Reverse((
                        rank,
                        before_index,
                        parts[before_index].as_deref().unwrap().to_string(),
                        merged,
                    )));
                }
            }
        }
        parts.into_iter().flatten().collect()
    }

    /// Raw bytes for one token id.
    ///
    /// Type-3/type-4 tokens carry their literal UTF-8 string (they can contain
    /// characters outside the byte alphabet). Every other token is decoded one
    /// character at a time through the inverse GPT-2 alphabet.
    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>, TokenizerError> {
        let token = self
            .tokens
            .get(id as usize)
            .ok_or(TokenizerError::UnknownTokenId {
                id,
                vocab_size: self.tokens.len(),
            })?;
        if matches!(
            self.token_types.get(id as usize),
            Some(&ty) if ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED
        ) {
            return Ok(token.as_bytes().to_vec());
        }
        let mut bytes = Vec::with_capacity(token.len());
        for ch in token.chars() {
            let byte =
                unicode_to_byte(ch).ok_or(TokenizerError::TokenOutsideByteAlphabet { id, ch })?;
            bytes.push(byte);
        }
        Ok(bytes)
    }

    /// Decode ids with replacement characters for invalid UTF-8, matching the
    /// reference's default `bytes.decode("utf-8", errors="replace")`.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(&self.token_bytes(*id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Decode ids and reject invalid UTF-8 with a typed error.
    pub fn decode_strict(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(&self.token_bytes(*id)?);
        }
        String::from_utf8(bytes).map_err(|err| TokenizerError::InvalidUtf8 {
            message: err.to_string(),
        })
    }
}

fn hf_normalizer(root: &Value) -> Result<Option<String>, TokenizerError> {
    let Some(normalizer) = root.get("normalizer") else {
        return Ok(None);
    };
    if normalizer.is_null() {
        return Ok(None);
    }
    match normalizer {
        Value::String(name) => normalize_hf_normalizer_name(name).map(Some),
        Value::Object(object) => {
            let kind = object.get("type").and_then(Value::as_str).ok_or_else(|| {
                TokenizerError::InvalidConfig {
                    message: "tokenizer.json normalizer.type must be a string".to_string(),
                }
            })?;
            match kind {
                "NFC" | "nfc" => Ok(Some("nfc".to_string())),
                "Sequence" => {
                    let mut found = None;
                    if let Some(items) = object.get("normalizers").and_then(Value::as_array) {
                        for item in items {
                            let nested = hf_normalizer(&json!({"normalizer": item}))?;
                            if nested.is_some() {
                                if found.is_some() {
                                    return Err(TokenizerError::InvalidConfig {
                                        message: "tokenizer.json normalizer Sequence has more than one supported normalizer".to_string(),
                                    });
                                }
                                found = nested;
                            }
                        }
                    }
                    Ok(found)
                }
                other => Err(TokenizerError::InvalidNormalizer(other.to_string())),
            }
        }
        _ => Err(TokenizerError::InvalidConfig {
            message: "tokenizer.json normalizer must be a string, object, or null".to_string(),
        }),
    }
}

fn normalize_hf_normalizer_name(name: &str) -> Result<String, TokenizerError> {
    match name.trim().to_ascii_lowercase().as_str() {
        "" => Ok(String::new()),
        "nfc" => Ok("nfc".to_string()),
        other => Err(TokenizerError::InvalidNormalizer(other.to_string())),
    }
}

fn collect_hf_split_patterns(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Array(items) => {
            for item in items {
                collect_hf_split_patterns(item, out);
            }
        }
        Value::Object(object) => {
            if object.get("type").and_then(Value::as_str) == Some("Split") {
                if let Some(pattern) = object.get("pattern") {
                    match pattern {
                        Value::String(pattern) => out.push(pattern.clone()),
                        Value::Object(pattern) => {
                            if let Some(Value::String(pattern)) = pattern.get("Regex") {
                                out.push(pattern.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
            for item in object.values() {
                collect_hf_split_patterns(item, out);
            }
        }
        _ => {}
    }
}

fn infer_hf_pre_tokenizer(root: &Value) -> Option<String> {
    let mut patterns = Vec::new();
    collect_hf_split_patterns(
        root.get("pre_tokenizer").unwrap_or(&Value::Null),
        &mut patterns,
    );
    if patterns.is_empty() {
        return None;
    }
    if patterns.iter().any(|pattern| {
        pattern.contains("'(?i:[sdmt]|ll|ve|re)") || pattern.contains("'(?i:[sdmt]|ll|ve|re")
    }) {
        return Some("ling32".to_string());
    }
    if patterns.len() >= 3
        && patterns
            .iter()
            .any(|pattern| pattern.contains(r"\p{N}{1,3}"))
        && patterns
            .iter()
            .any(|pattern| pattern.contains("一-龥") && pattern.contains("ゟ"))
    {
        return Some("deepseek3".to_string());
    }
    if patterns
        .iter()
        .any(|pattern| pattern.contains(r"\p{Lu}") && pattern.contains(r"\p{Lt}"))
    {
        return Some("o200k".to_string());
    }
    if patterns.iter().any(|pattern| pattern.contains(r"\p{M}")) {
        return Some("qwen35".to_string());
    }
    if patterns
        .iter()
        .any(|pattern| pattern.contains(r"[^\r\n\p{L}\p{N}]?\p{L}+"))
    {
        return Some("qwen2".to_string());
    }
    None
}

fn plain_byte_spans(text: &str, plain: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let char_count = text.chars().count();
    let mut offsets: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
    offsets.push(text.len());
    let mut spans: Vec<(usize, usize)> = plain
        .iter()
        .filter_map(|(start, end)| {
            let start = (*start).min(char_count);
            let end = (*end).min(char_count);
            (start < end).then_some((offsets[start], offsets[end]))
        })
        .collect();
    spans.sort_unstable();
    spans
}

#[derive(Debug)]
struct PromptEntry {
    text: String,
    plain: Vec<(usize, usize)>,
    ids: Vec<u32>,
    ends: Vec<usize>,
    counts: Vec<usize>,
}

/// Incremental prompt encoder ported from Upstream's `PromptEncoder`.
///
/// It returns the same ids as `Tokenizer::encode_with_plain(text, true, plain)`
/// while reusing the ids up to a shared special-token boundary from a recent
/// prompt. A few recent prompts are kept (default 4); a prompt that reuses
/// more than half of an earlier prompt replaces that entry. `store=false`
/// reads the cache without writing an entry (useful for token counts).
#[derive(Debug)]
pub struct PromptEncoder {
    tokenizer: Arc<Tokenizer>,
    keep: usize,
    entries: Mutex<Vec<Arc<PromptEntry>>>,
    last_reused: AtomicUsize,
}

impl PromptEncoder {
    pub fn new(tokenizer: Arc<Tokenizer>, keep: usize) -> Self {
        Self {
            tokenizer,
            keep: keep.max(1),
            entries: Mutex::new(Vec::new()),
            last_reused: AtomicUsize::new(0),
        }
    }

    /// Characters reused from an earlier prompt by the last encode.
    pub fn last_reused(&self) -> usize {
        self.last_reused.load(AtomicOrdering::SeqCst)
    }

    /// Number of cached prompt entries.
    pub fn entries_len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    /// Encode with this encoder's cache. `plain` uses Python character spans
    /// and `store=false` leaves the cache untouched.
    pub fn encode(
        &self,
        text: &str,
        plain: &[(usize, usize)],
        store: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        let mut plain: Vec<(usize, usize)> = plain.to_vec();
        plain.sort_unstable();
        let snapshot = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let margin = self.tokenizer.max_special_len().saturating_sub(1);
        let mut source: Option<(usize, Arc<PromptEntry>, usize)> = None;
        for (index, entry) in snapshot.iter().enumerate() {
            let common = common_prefix_len(&entry.text, text);
            let same = plain_agree_until(&entry.plain, &plain, common);
            if same < margin {
                continue;
            }
            let threshold = same - margin;
            let k = entry.ends.partition_point(|&end| end <= threshold) as isize - 1;
            if k < 0 {
                continue;
            }
            let k = k as usize;
            let better = match &source {
                None => true,
                Some((_, _, best_k)) => {
                    entry.ends[k] > snapshot[source.as_ref().unwrap().0].ends[*best_k]
                }
            };
            if better {
                source = Some((index, Arc::clone(entry), k));
            }
        }

        let (ids, ends, counts) = if let Some((_, entry, k)) = &source {
            let c = entry.ends[*k];
            let n = entry.counts[*k];
            let rest: Vec<(usize, usize)> = plain
                .iter()
                .filter(|(_, end)| *end > c)
                .map(|(start, end)| (start.saturating_sub(c), end - c))
                .collect();
            let byte_c = char_index_to_byte(text, c);
            let (tail, marks) = self.tokenizer.encode_marked(&text[byte_c..], true, &rest)?;
            let mut ids = entry.ids[..n].to_vec();
            ids.extend_from_slice(&tail);
            let mut ends = entry.ends[..=*k].to_vec();
            ends.extend(marks.iter().map(|(end, _)| c + end));
            let mut counts = entry.counts[..=*k].to_vec();
            counts.extend(marks.iter().map(|(_, count)| n + count));
            self.last_reused.store(c, AtomicOrdering::SeqCst);
            (ids, ends, counts)
        } else {
            let (ids, marks) = self.tokenizer.encode_marked(text, true, &plain)?;
            let mut ends = Vec::with_capacity(marks.len());
            let mut counts = Vec::with_capacity(marks.len());
            for (end, count) in marks {
                ends.push(end);
                counts.push(count);
            }
            self.last_reused.store(0, AtomicOrdering::SeqCst);
            (ids, ends, counts)
        };

        let returned = ids.clone();
        if store {
            let old = source.as_ref().and_then(|(index, entry, k)| {
                (2 * entry.ends[*k] > entry.text.chars().count()).then_some(*index)
            });
            let mut next = Vec::with_capacity(self.keep);
            next.push(Arc::new(PromptEntry {
                text: text.to_string(),
                plain,
                ids,
                ends,
                counts,
            }));
            for (index, entry) in snapshot.iter().enumerate() {
                if old == Some(index) {
                    continue;
                }
                if next.len() >= self.keep {
                    break;
                }
                next.push(Arc::clone(entry));
            }
            *self
                .entries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = next;
        }
        Ok(returned)
    }

    /// Convenience encode with no plain spans, storing the result.
    pub fn encode_prompt(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.encode(text, &[], true)
    }

    /// Forget an entry whose ids were refused by the engine.
    pub fn forget(&self, ids: &[u32]) {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .retain(|entry| entry.ids.as_slice() != ids);
    }

    /// Drop every cached prompt.
    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }
}

fn common_prefix_len(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(left, right)| left == right)
        .count()
}

fn plain_agree_until(a: &[(usize, usize)], b: &[(usize, usize)], limit: usize) -> usize {
    let clip = |spans: &[(usize, usize)]| -> Vec<(usize, usize)> {
        spans
            .iter()
            .filter(|(start, end)| *start < limit && *end > *start)
            .map(|(start, end)| (*start, (*end).min(limit)))
            .collect()
    };
    let clipped_a = clip(a);
    let clipped_b = clip(b);
    for ((start_a, end_a), (start_b, end_b)) in clipped_a.iter().zip(clipped_b.iter()) {
        if (start_a, end_a) != (start_b, end_b) {
            return if start_a != start_b {
                (*start_a).min(*start_b)
            } else {
                (*end_a).min(*end_b)
            };
        }
    }
    if clipped_a.len() != clipped_b.len() {
        let longer = if clipped_a.len() > clipped_b.len() {
            &clipped_a
        } else {
            &clipped_b
        };
        return longer[clipped_a.len().min(clipped_b.len())].0;
    }
    limit
}

fn char_index_to_byte(text: &str, index: usize) -> usize {
    if index == 0 {
        return 0;
    }
    text.char_indices()
        .nth(index)
        .map(|(byte, _)| byte)
        .unwrap_or(text.len())
}

fn read_text(path: &Path) -> Result<String, TokenizerError> {
    fs::read_to_string(path).map_err(|err| TokenizerError::Io {
        path: path.display().to_string(),
        message: err.to_string(),
    })
}

fn write_bytes(path: &Path, bytes: &[u8]) -> Result<(), TokenizerError> {
    fs::write(path, bytes).map_err(|err| TokenizerError::Io {
        path: path.display().to_string(),
        message: err.to_string(),
    })
}

fn write_text_json(path: &Path, value: &Value) -> Result<(), TokenizerError> {
    let mut bytes =
        serde_json::to_vec_pretty(value).map_err(|err| TokenizerError::InvalidJson {
            path: path.display().to_string(),
            message: err.to_string(),
        })?;
    bytes.push(b'\n');
    write_bytes(path, &bytes)
}

fn gguf_tokenizer_error(path: &Path, err: GgufError) -> TokenizerError {
    TokenizerError::InvalidConfig {
        message: format!(
            "cannot read GGUF tokenizer metadata from {}: {err}",
            path.display()
        ),
    }
}

// Generated from Python 3.14 unicodedata (Unicode 16.0.0).
static NFC_DECOMP: &[(u32, &[u32])] = &[
    (192, &[0x0041, 0x0300]),
    (193, &[0x0041, 0x0301]),
    (194, &[0x0041, 0x0302]),
    (195, &[0x0041, 0x0303]),
    (196, &[0x0041, 0x0308]),
    (197, &[0x0041, 0x030A]),
    (199, &[0x0043, 0x0327]),
    (200, &[0x0045, 0x0300]),
    (201, &[0x0045, 0x0301]),
    (202, &[0x0045, 0x0302]),
    (203, &[0x0045, 0x0308]),
    (204, &[0x0049, 0x0300]),
    (205, &[0x0049, 0x0301]),
    (206, &[0x0049, 0x0302]),
    (207, &[0x0049, 0x0308]),
    (209, &[0x004E, 0x0303]),
    (210, &[0x004F, 0x0300]),
    (211, &[0x004F, 0x0301]),
    (212, &[0x004F, 0x0302]),
    (213, &[0x004F, 0x0303]),
    (214, &[0x004F, 0x0308]),
    (217, &[0x0055, 0x0300]),
    (218, &[0x0055, 0x0301]),
    (219, &[0x0055, 0x0302]),
    (220, &[0x0055, 0x0308]),
    (221, &[0x0059, 0x0301]),
    (224, &[0x0061, 0x0300]),
    (225, &[0x0061, 0x0301]),
    (226, &[0x0061, 0x0302]),
    (227, &[0x0061, 0x0303]),
    (228, &[0x0061, 0x0308]),
    (229, &[0x0061, 0x030A]),
    (231, &[0x0063, 0x0327]),
    (232, &[0x0065, 0x0300]),
    (233, &[0x0065, 0x0301]),
    (234, &[0x0065, 0x0302]),
    (235, &[0x0065, 0x0308]),
    (236, &[0x0069, 0x0300]),
    (237, &[0x0069, 0x0301]),
    (238, &[0x0069, 0x0302]),
    (239, &[0x0069, 0x0308]),
    (241, &[0x006E, 0x0303]),
    (242, &[0x006F, 0x0300]),
    (243, &[0x006F, 0x0301]),
    (244, &[0x006F, 0x0302]),
    (245, &[0x006F, 0x0303]),
    (246, &[0x006F, 0x0308]),
    (249, &[0x0075, 0x0300]),
    (250, &[0x0075, 0x0301]),
    (251, &[0x0075, 0x0302]),
    (252, &[0x0075, 0x0308]),
    (253, &[0x0079, 0x0301]),
    (255, &[0x0079, 0x0308]),
    (256, &[0x0041, 0x0304]),
    (257, &[0x0061, 0x0304]),
    (258, &[0x0041, 0x0306]),
    (259, &[0x0061, 0x0306]),
    (260, &[0x0041, 0x0328]),
    (261, &[0x0061, 0x0328]),
    (262, &[0x0043, 0x0301]),
    (263, &[0x0063, 0x0301]),
    (264, &[0x0043, 0x0302]),
    (265, &[0x0063, 0x0302]),
    (266, &[0x0043, 0x0307]),
    (267, &[0x0063, 0x0307]),
    (268, &[0x0043, 0x030C]),
    (269, &[0x0063, 0x030C]),
    (270, &[0x0044, 0x030C]),
    (271, &[0x0064, 0x030C]),
    (274, &[0x0045, 0x0304]),
    (275, &[0x0065, 0x0304]),
    (276, &[0x0045, 0x0306]),
    (277, &[0x0065, 0x0306]),
    (278, &[0x0045, 0x0307]),
    (279, &[0x0065, 0x0307]),
    (280, &[0x0045, 0x0328]),
    (281, &[0x0065, 0x0328]),
    (282, &[0x0045, 0x030C]),
    (283, &[0x0065, 0x030C]),
    (284, &[0x0047, 0x0302]),
    (285, &[0x0067, 0x0302]),
    (286, &[0x0047, 0x0306]),
    (287, &[0x0067, 0x0306]),
    (288, &[0x0047, 0x0307]),
    (289, &[0x0067, 0x0307]),
    (290, &[0x0047, 0x0327]),
    (291, &[0x0067, 0x0327]),
    (292, &[0x0048, 0x0302]),
    (293, &[0x0068, 0x0302]),
    (296, &[0x0049, 0x0303]),
    (297, &[0x0069, 0x0303]),
    (298, &[0x0049, 0x0304]),
    (299, &[0x0069, 0x0304]),
    (300, &[0x0049, 0x0306]),
    (301, &[0x0069, 0x0306]),
    (302, &[0x0049, 0x0328]),
    (303, &[0x0069, 0x0328]),
    (304, &[0x0049, 0x0307]),
    (308, &[0x004A, 0x0302]),
    (309, &[0x006A, 0x0302]),
    (310, &[0x004B, 0x0327]),
    (311, &[0x006B, 0x0327]),
    (313, &[0x004C, 0x0301]),
    (314, &[0x006C, 0x0301]),
    (315, &[0x004C, 0x0327]),
    (316, &[0x006C, 0x0327]),
    (317, &[0x004C, 0x030C]),
    (318, &[0x006C, 0x030C]),
    (323, &[0x004E, 0x0301]),
    (324, &[0x006E, 0x0301]),
    (325, &[0x004E, 0x0327]),
    (326, &[0x006E, 0x0327]),
    (327, &[0x004E, 0x030C]),
    (328, &[0x006E, 0x030C]),
    (332, &[0x004F, 0x0304]),
    (333, &[0x006F, 0x0304]),
    (334, &[0x004F, 0x0306]),
    (335, &[0x006F, 0x0306]),
    (336, &[0x004F, 0x030B]),
    (337, &[0x006F, 0x030B]),
    (340, &[0x0052, 0x0301]),
    (341, &[0x0072, 0x0301]),
    (342, &[0x0052, 0x0327]),
    (343, &[0x0072, 0x0327]),
    (344, &[0x0052, 0x030C]),
    (345, &[0x0072, 0x030C]),
    (346, &[0x0053, 0x0301]),
    (347, &[0x0073, 0x0301]),
    (348, &[0x0053, 0x0302]),
    (349, &[0x0073, 0x0302]),
    (350, &[0x0053, 0x0327]),
    (351, &[0x0073, 0x0327]),
    (352, &[0x0053, 0x030C]),
    (353, &[0x0073, 0x030C]),
    (354, &[0x0054, 0x0327]),
    (355, &[0x0074, 0x0327]),
    (356, &[0x0054, 0x030C]),
    (357, &[0x0074, 0x030C]),
    (360, &[0x0055, 0x0303]),
    (361, &[0x0075, 0x0303]),
    (362, &[0x0055, 0x0304]),
    (363, &[0x0075, 0x0304]),
    (364, &[0x0055, 0x0306]),
    (365, &[0x0075, 0x0306]),
    (366, &[0x0055, 0x030A]),
    (367, &[0x0075, 0x030A]),
    (368, &[0x0055, 0x030B]),
    (369, &[0x0075, 0x030B]),
    (370, &[0x0055, 0x0328]),
    (371, &[0x0075, 0x0328]),
    (372, &[0x0057, 0x0302]),
    (373, &[0x0077, 0x0302]),
    (374, &[0x0059, 0x0302]),
    (375, &[0x0079, 0x0302]),
    (376, &[0x0059, 0x0308]),
    (377, &[0x005A, 0x0301]),
    (378, &[0x007A, 0x0301]),
    (379, &[0x005A, 0x0307]),
    (380, &[0x007A, 0x0307]),
    (381, &[0x005A, 0x030C]),
    (382, &[0x007A, 0x030C]),
    (416, &[0x004F, 0x031B]),
    (417, &[0x006F, 0x031B]),
    (431, &[0x0055, 0x031B]),
    (432, &[0x0075, 0x031B]),
    (461, &[0x0041, 0x030C]),
    (462, &[0x0061, 0x030C]),
    (463, &[0x0049, 0x030C]),
    (464, &[0x0069, 0x030C]),
    (465, &[0x004F, 0x030C]),
    (466, &[0x006F, 0x030C]),
    (467, &[0x0055, 0x030C]),
    (468, &[0x0075, 0x030C]),
    (469, &[0x00DC, 0x0304]),
    (470, &[0x00FC, 0x0304]),
    (471, &[0x00DC, 0x0301]),
    (472, &[0x00FC, 0x0301]),
    (473, &[0x00DC, 0x030C]),
    (474, &[0x00FC, 0x030C]),
    (475, &[0x00DC, 0x0300]),
    (476, &[0x00FC, 0x0300]),
    (478, &[0x00C4, 0x0304]),
    (479, &[0x00E4, 0x0304]),
    (480, &[0x0226, 0x0304]),
    (481, &[0x0227, 0x0304]),
    (482, &[0x00C6, 0x0304]),
    (483, &[0x00E6, 0x0304]),
    (486, &[0x0047, 0x030C]),
    (487, &[0x0067, 0x030C]),
    (488, &[0x004B, 0x030C]),
    (489, &[0x006B, 0x030C]),
    (490, &[0x004F, 0x0328]),
    (491, &[0x006F, 0x0328]),
    (492, &[0x01EA, 0x0304]),
    (493, &[0x01EB, 0x0304]),
    (494, &[0x01B7, 0x030C]),
    (495, &[0x0292, 0x030C]),
    (496, &[0x006A, 0x030C]),
    (500, &[0x0047, 0x0301]),
    (501, &[0x0067, 0x0301]),
    (504, &[0x004E, 0x0300]),
    (505, &[0x006E, 0x0300]),
    (506, &[0x00C5, 0x0301]),
    (507, &[0x00E5, 0x0301]),
    (508, &[0x00C6, 0x0301]),
    (509, &[0x00E6, 0x0301]),
    (510, &[0x00D8, 0x0301]),
    (511, &[0x00F8, 0x0301]),
    (512, &[0x0041, 0x030F]),
    (513, &[0x0061, 0x030F]),
    (514, &[0x0041, 0x0311]),
    (515, &[0x0061, 0x0311]),
    (516, &[0x0045, 0x030F]),
    (517, &[0x0065, 0x030F]),
    (518, &[0x0045, 0x0311]),
    (519, &[0x0065, 0x0311]),
    (520, &[0x0049, 0x030F]),
    (521, &[0x0069, 0x030F]),
    (522, &[0x0049, 0x0311]),
    (523, &[0x0069, 0x0311]),
    (524, &[0x004F, 0x030F]),
    (525, &[0x006F, 0x030F]),
    (526, &[0x004F, 0x0311]),
    (527, &[0x006F, 0x0311]),
    (528, &[0x0052, 0x030F]),
    (529, &[0x0072, 0x030F]),
    (530, &[0x0052, 0x0311]),
    (531, &[0x0072, 0x0311]),
    (532, &[0x0055, 0x030F]),
    (533, &[0x0075, 0x030F]),
    (534, &[0x0055, 0x0311]),
    (535, &[0x0075, 0x0311]),
    (536, &[0x0053, 0x0326]),
    (537, &[0x0073, 0x0326]),
    (538, &[0x0054, 0x0326]),
    (539, &[0x0074, 0x0326]),
    (542, &[0x0048, 0x030C]),
    (543, &[0x0068, 0x030C]),
    (550, &[0x0041, 0x0307]),
    (551, &[0x0061, 0x0307]),
    (552, &[0x0045, 0x0327]),
    (553, &[0x0065, 0x0327]),
    (554, &[0x00D6, 0x0304]),
    (555, &[0x00F6, 0x0304]),
    (556, &[0x00D5, 0x0304]),
    (557, &[0x00F5, 0x0304]),
    (558, &[0x004F, 0x0307]),
    (559, &[0x006F, 0x0307]),
    (560, &[0x022E, 0x0304]),
    (561, &[0x022F, 0x0304]),
    (562, &[0x0059, 0x0304]),
    (563, &[0x0079, 0x0304]),
    (832, &[0x0300]),
    (833, &[0x0301]),
    (835, &[0x0313]),
    (836, &[0x0308, 0x0301]),
    (884, &[0x02B9]),
    (894, &[0x003B]),
    (901, &[0x00A8, 0x0301]),
    (902, &[0x0391, 0x0301]),
    (903, &[0x00B7]),
    (904, &[0x0395, 0x0301]),
    (905, &[0x0397, 0x0301]),
    (906, &[0x0399, 0x0301]),
    (908, &[0x039F, 0x0301]),
    (910, &[0x03A5, 0x0301]),
    (911, &[0x03A9, 0x0301]),
    (912, &[0x03CA, 0x0301]),
    (938, &[0x0399, 0x0308]),
    (939, &[0x03A5, 0x0308]),
    (940, &[0x03B1, 0x0301]),
    (941, &[0x03B5, 0x0301]),
    (942, &[0x03B7, 0x0301]),
    (943, &[0x03B9, 0x0301]),
    (944, &[0x03CB, 0x0301]),
    (970, &[0x03B9, 0x0308]),
    (971, &[0x03C5, 0x0308]),
    (972, &[0x03BF, 0x0301]),
    (973, &[0x03C5, 0x0301]),
    (974, &[0x03C9, 0x0301]),
    (979, &[0x03D2, 0x0301]),
    (980, &[0x03D2, 0x0308]),
    (1024, &[0x0415, 0x0300]),
    (1025, &[0x0415, 0x0308]),
    (1027, &[0x0413, 0x0301]),
    (1031, &[0x0406, 0x0308]),
    (1036, &[0x041A, 0x0301]),
    (1037, &[0x0418, 0x0300]),
    (1038, &[0x0423, 0x0306]),
    (1049, &[0x0418, 0x0306]),
    (1081, &[0x0438, 0x0306]),
    (1104, &[0x0435, 0x0300]),
    (1105, &[0x0435, 0x0308]),
    (1107, &[0x0433, 0x0301]),
    (1111, &[0x0456, 0x0308]),
    (1116, &[0x043A, 0x0301]),
    (1117, &[0x0438, 0x0300]),
    (1118, &[0x0443, 0x0306]),
    (1142, &[0x0474, 0x030F]),
    (1143, &[0x0475, 0x030F]),
    (1217, &[0x0416, 0x0306]),
    (1218, &[0x0436, 0x0306]),
    (1232, &[0x0410, 0x0306]),
    (1233, &[0x0430, 0x0306]),
    (1234, &[0x0410, 0x0308]),
    (1235, &[0x0430, 0x0308]),
    (1238, &[0x0415, 0x0306]),
    (1239, &[0x0435, 0x0306]),
    (1242, &[0x04D8, 0x0308]),
    (1243, &[0x04D9, 0x0308]),
    (1244, &[0x0416, 0x0308]),
    (1245, &[0x0436, 0x0308]),
    (1246, &[0x0417, 0x0308]),
    (1247, &[0x0437, 0x0308]),
    (1250, &[0x0418, 0x0304]),
    (1251, &[0x0438, 0x0304]),
    (1252, &[0x0418, 0x0308]),
    (1253, &[0x0438, 0x0308]),
    (1254, &[0x041E, 0x0308]),
    (1255, &[0x043E, 0x0308]),
    (1258, &[0x04E8, 0x0308]),
    (1259, &[0x04E9, 0x0308]),
    (1260, &[0x042D, 0x0308]),
    (1261, &[0x044D, 0x0308]),
    (1262, &[0x0423, 0x0304]),
    (1263, &[0x0443, 0x0304]),
    (1264, &[0x0423, 0x0308]),
    (1265, &[0x0443, 0x0308]),
    (1266, &[0x0423, 0x030B]),
    (1267, &[0x0443, 0x030B]),
    (1268, &[0x0427, 0x0308]),
    (1269, &[0x0447, 0x0308]),
    (1272, &[0x042B, 0x0308]),
    (1273, &[0x044B, 0x0308]),
    (1570, &[0x0627, 0x0653]),
    (1571, &[0x0627, 0x0654]),
    (1572, &[0x0648, 0x0654]),
    (1573, &[0x0627, 0x0655]),
    (1574, &[0x064A, 0x0654]),
    (1728, &[0x06D5, 0x0654]),
    (1730, &[0x06C1, 0x0654]),
    (1747, &[0x06D2, 0x0654]),
    (2345, &[0x0928, 0x093C]),
    (2353, &[0x0930, 0x093C]),
    (2356, &[0x0933, 0x093C]),
    (2392, &[0x0915, 0x093C]),
    (2393, &[0x0916, 0x093C]),
    (2394, &[0x0917, 0x093C]),
    (2395, &[0x091C, 0x093C]),
    (2396, &[0x0921, 0x093C]),
    (2397, &[0x0922, 0x093C]),
    (2398, &[0x092B, 0x093C]),
    (2399, &[0x092F, 0x093C]),
    (2507, &[0x09C7, 0x09BE]),
    (2508, &[0x09C7, 0x09D7]),
    (2524, &[0x09A1, 0x09BC]),
    (2525, &[0x09A2, 0x09BC]),
    (2527, &[0x09AF, 0x09BC]),
    (2611, &[0x0A32, 0x0A3C]),
    (2614, &[0x0A38, 0x0A3C]),
    (2649, &[0x0A16, 0x0A3C]),
    (2650, &[0x0A17, 0x0A3C]),
    (2651, &[0x0A1C, 0x0A3C]),
    (2654, &[0x0A2B, 0x0A3C]),
    (2888, &[0x0B47, 0x0B56]),
    (2891, &[0x0B47, 0x0B3E]),
    (2892, &[0x0B47, 0x0B57]),
    (2908, &[0x0B21, 0x0B3C]),
    (2909, &[0x0B22, 0x0B3C]),
    (2964, &[0x0B92, 0x0BD7]),
    (3018, &[0x0BC6, 0x0BBE]),
    (3019, &[0x0BC7, 0x0BBE]),
    (3020, &[0x0BC6, 0x0BD7]),
    (3144, &[0x0C46, 0x0C56]),
    (3264, &[0x0CBF, 0x0CD5]),
    (3271, &[0x0CC6, 0x0CD5]),
    (3272, &[0x0CC6, 0x0CD6]),
    (3274, &[0x0CC6, 0x0CC2]),
    (3275, &[0x0CCA, 0x0CD5]),
    (3402, &[0x0D46, 0x0D3E]),
    (3403, &[0x0D47, 0x0D3E]),
    (3404, &[0x0D46, 0x0D57]),
    (3546, &[0x0DD9, 0x0DCA]),
    (3548, &[0x0DD9, 0x0DCF]),
    (3549, &[0x0DDC, 0x0DCA]),
    (3550, &[0x0DD9, 0x0DDF]),
    (3907, &[0x0F42, 0x0FB7]),
    (3917, &[0x0F4C, 0x0FB7]),
    (3922, &[0x0F51, 0x0FB7]),
    (3927, &[0x0F56, 0x0FB7]),
    (3932, &[0x0F5B, 0x0FB7]),
    (3945, &[0x0F40, 0x0FB5]),
    (3955, &[0x0F71, 0x0F72]),
    (3957, &[0x0F71, 0x0F74]),
    (3958, &[0x0FB2, 0x0F80]),
    (3960, &[0x0FB3, 0x0F80]),
    (3969, &[0x0F71, 0x0F80]),
    (3987, &[0x0F92, 0x0FB7]),
    (3997, &[0x0F9C, 0x0FB7]),
    (4002, &[0x0FA1, 0x0FB7]),
    (4007, &[0x0FA6, 0x0FB7]),
    (4012, &[0x0FAB, 0x0FB7]),
    (4025, &[0x0F90, 0x0FB5]),
    (4134, &[0x1025, 0x102E]),
    (6918, &[0x1B05, 0x1B35]),
    (6920, &[0x1B07, 0x1B35]),
    (6922, &[0x1B09, 0x1B35]),
    (6924, &[0x1B0B, 0x1B35]),
    (6926, &[0x1B0D, 0x1B35]),
    (6930, &[0x1B11, 0x1B35]),
    (6971, &[0x1B3A, 0x1B35]),
    (6973, &[0x1B3C, 0x1B35]),
    (6976, &[0x1B3E, 0x1B35]),
    (6977, &[0x1B3F, 0x1B35]),
    (6979, &[0x1B42, 0x1B35]),
    (7680, &[0x0041, 0x0325]),
    (7681, &[0x0061, 0x0325]),
    (7682, &[0x0042, 0x0307]),
    (7683, &[0x0062, 0x0307]),
    (7684, &[0x0042, 0x0323]),
    (7685, &[0x0062, 0x0323]),
    (7686, &[0x0042, 0x0331]),
    (7687, &[0x0062, 0x0331]),
    (7688, &[0x00C7, 0x0301]),
    (7689, &[0x00E7, 0x0301]),
    (7690, &[0x0044, 0x0307]),
    (7691, &[0x0064, 0x0307]),
    (7692, &[0x0044, 0x0323]),
    (7693, &[0x0064, 0x0323]),
    (7694, &[0x0044, 0x0331]),
    (7695, &[0x0064, 0x0331]),
    (7696, &[0x0044, 0x0327]),
    (7697, &[0x0064, 0x0327]),
    (7698, &[0x0044, 0x032D]),
    (7699, &[0x0064, 0x032D]),
    (7700, &[0x0112, 0x0300]),
    (7701, &[0x0113, 0x0300]),
    (7702, &[0x0112, 0x0301]),
    (7703, &[0x0113, 0x0301]),
    (7704, &[0x0045, 0x032D]),
    (7705, &[0x0065, 0x032D]),
    (7706, &[0x0045, 0x0330]),
    (7707, &[0x0065, 0x0330]),
    (7708, &[0x0228, 0x0306]),
    (7709, &[0x0229, 0x0306]),
    (7710, &[0x0046, 0x0307]),
    (7711, &[0x0066, 0x0307]),
    (7712, &[0x0047, 0x0304]),
    (7713, &[0x0067, 0x0304]),
    (7714, &[0x0048, 0x0307]),
    (7715, &[0x0068, 0x0307]),
    (7716, &[0x0048, 0x0323]),
    (7717, &[0x0068, 0x0323]),
    (7718, &[0x0048, 0x0308]),
    (7719, &[0x0068, 0x0308]),
    (7720, &[0x0048, 0x0327]),
    (7721, &[0x0068, 0x0327]),
    (7722, &[0x0048, 0x032E]),
    (7723, &[0x0068, 0x032E]),
    (7724, &[0x0049, 0x0330]),
    (7725, &[0x0069, 0x0330]),
    (7726, &[0x00CF, 0x0301]),
    (7727, &[0x00EF, 0x0301]),
    (7728, &[0x004B, 0x0301]),
    (7729, &[0x006B, 0x0301]),
    (7730, &[0x004B, 0x0323]),
    (7731, &[0x006B, 0x0323]),
    (7732, &[0x004B, 0x0331]),
    (7733, &[0x006B, 0x0331]),
    (7734, &[0x004C, 0x0323]),
    (7735, &[0x006C, 0x0323]),
    (7736, &[0x1E36, 0x0304]),
    (7737, &[0x1E37, 0x0304]),
    (7738, &[0x004C, 0x0331]),
    (7739, &[0x006C, 0x0331]),
    (7740, &[0x004C, 0x032D]),
    (7741, &[0x006C, 0x032D]),
    (7742, &[0x004D, 0x0301]),
    (7743, &[0x006D, 0x0301]),
    (7744, &[0x004D, 0x0307]),
    (7745, &[0x006D, 0x0307]),
    (7746, &[0x004D, 0x0323]),
    (7747, &[0x006D, 0x0323]),
    (7748, &[0x004E, 0x0307]),
    (7749, &[0x006E, 0x0307]),
    (7750, &[0x004E, 0x0323]),
    (7751, &[0x006E, 0x0323]),
    (7752, &[0x004E, 0x0331]),
    (7753, &[0x006E, 0x0331]),
    (7754, &[0x004E, 0x032D]),
    (7755, &[0x006E, 0x032D]),
    (7756, &[0x00D5, 0x0301]),
    (7757, &[0x00F5, 0x0301]),
    (7758, &[0x00D5, 0x0308]),
    (7759, &[0x00F5, 0x0308]),
    (7760, &[0x014C, 0x0300]),
    (7761, &[0x014D, 0x0300]),
    (7762, &[0x014C, 0x0301]),
    (7763, &[0x014D, 0x0301]),
    (7764, &[0x0050, 0x0301]),
    (7765, &[0x0070, 0x0301]),
    (7766, &[0x0050, 0x0307]),
    (7767, &[0x0070, 0x0307]),
    (7768, &[0x0052, 0x0307]),
    (7769, &[0x0072, 0x0307]),
    (7770, &[0x0052, 0x0323]),
    (7771, &[0x0072, 0x0323]),
    (7772, &[0x1E5A, 0x0304]),
    (7773, &[0x1E5B, 0x0304]),
    (7774, &[0x0052, 0x0331]),
    (7775, &[0x0072, 0x0331]),
    (7776, &[0x0053, 0x0307]),
    (7777, &[0x0073, 0x0307]),
    (7778, &[0x0053, 0x0323]),
    (7779, &[0x0073, 0x0323]),
    (7780, &[0x015A, 0x0307]),
    (7781, &[0x015B, 0x0307]),
    (7782, &[0x0160, 0x0307]),
    (7783, &[0x0161, 0x0307]),
    (7784, &[0x1E62, 0x0307]),
    (7785, &[0x1E63, 0x0307]),
    (7786, &[0x0054, 0x0307]),
    (7787, &[0x0074, 0x0307]),
    (7788, &[0x0054, 0x0323]),
    (7789, &[0x0074, 0x0323]),
    (7790, &[0x0054, 0x0331]),
    (7791, &[0x0074, 0x0331]),
    (7792, &[0x0054, 0x032D]),
    (7793, &[0x0074, 0x032D]),
    (7794, &[0x0055, 0x0324]),
    (7795, &[0x0075, 0x0324]),
    (7796, &[0x0055, 0x0330]),
    (7797, &[0x0075, 0x0330]),
    (7798, &[0x0055, 0x032D]),
    (7799, &[0x0075, 0x032D]),
    (7800, &[0x0168, 0x0301]),
    (7801, &[0x0169, 0x0301]),
    (7802, &[0x016A, 0x0308]),
    (7803, &[0x016B, 0x0308]),
    (7804, &[0x0056, 0x0303]),
    (7805, &[0x0076, 0x0303]),
    (7806, &[0x0056, 0x0323]),
    (7807, &[0x0076, 0x0323]),
    (7808, &[0x0057, 0x0300]),
    (7809, &[0x0077, 0x0300]),
    (7810, &[0x0057, 0x0301]),
    (7811, &[0x0077, 0x0301]),
    (7812, &[0x0057, 0x0308]),
    (7813, &[0x0077, 0x0308]),
    (7814, &[0x0057, 0x0307]),
    (7815, &[0x0077, 0x0307]),
    (7816, &[0x0057, 0x0323]),
    (7817, &[0x0077, 0x0323]),
    (7818, &[0x0058, 0x0307]),
    (7819, &[0x0078, 0x0307]),
    (7820, &[0x0058, 0x0308]),
    (7821, &[0x0078, 0x0308]),
    (7822, &[0x0059, 0x0307]),
    (7823, &[0x0079, 0x0307]),
    (7824, &[0x005A, 0x0302]),
    (7825, &[0x007A, 0x0302]),
    (7826, &[0x005A, 0x0323]),
    (7827, &[0x007A, 0x0323]),
    (7828, &[0x005A, 0x0331]),
    (7829, &[0x007A, 0x0331]),
    (7830, &[0x0068, 0x0331]),
    (7831, &[0x0074, 0x0308]),
    (7832, &[0x0077, 0x030A]),
    (7833, &[0x0079, 0x030A]),
    (7835, &[0x017F, 0x0307]),
    (7840, &[0x0041, 0x0323]),
    (7841, &[0x0061, 0x0323]),
    (7842, &[0x0041, 0x0309]),
    (7843, &[0x0061, 0x0309]),
    (7844, &[0x00C2, 0x0301]),
    (7845, &[0x00E2, 0x0301]),
    (7846, &[0x00C2, 0x0300]),
    (7847, &[0x00E2, 0x0300]),
    (7848, &[0x00C2, 0x0309]),
    (7849, &[0x00E2, 0x0309]),
    (7850, &[0x00C2, 0x0303]),
    (7851, &[0x00E2, 0x0303]),
    (7852, &[0x1EA0, 0x0302]),
    (7853, &[0x1EA1, 0x0302]),
    (7854, &[0x0102, 0x0301]),
    (7855, &[0x0103, 0x0301]),
    (7856, &[0x0102, 0x0300]),
    (7857, &[0x0103, 0x0300]),
    (7858, &[0x0102, 0x0309]),
    (7859, &[0x0103, 0x0309]),
    (7860, &[0x0102, 0x0303]),
    (7861, &[0x0103, 0x0303]),
    (7862, &[0x1EA0, 0x0306]),
    (7863, &[0x1EA1, 0x0306]),
    (7864, &[0x0045, 0x0323]),
    (7865, &[0x0065, 0x0323]),
    (7866, &[0x0045, 0x0309]),
    (7867, &[0x0065, 0x0309]),
    (7868, &[0x0045, 0x0303]),
    (7869, &[0x0065, 0x0303]),
    (7870, &[0x00CA, 0x0301]),
    (7871, &[0x00EA, 0x0301]),
    (7872, &[0x00CA, 0x0300]),
    (7873, &[0x00EA, 0x0300]),
    (7874, &[0x00CA, 0x0309]),
    (7875, &[0x00EA, 0x0309]),
    (7876, &[0x00CA, 0x0303]),
    (7877, &[0x00EA, 0x0303]),
    (7878, &[0x1EB8, 0x0302]),
    (7879, &[0x1EB9, 0x0302]),
    (7880, &[0x0049, 0x0309]),
    (7881, &[0x0069, 0x0309]),
    (7882, &[0x0049, 0x0323]),
    (7883, &[0x0069, 0x0323]),
    (7884, &[0x004F, 0x0323]),
    (7885, &[0x006F, 0x0323]),
    (7886, &[0x004F, 0x0309]),
    (7887, &[0x006F, 0x0309]),
    (7888, &[0x00D4, 0x0301]),
    (7889, &[0x00F4, 0x0301]),
    (7890, &[0x00D4, 0x0300]),
    (7891, &[0x00F4, 0x0300]),
    (7892, &[0x00D4, 0x0309]),
    (7893, &[0x00F4, 0x0309]),
    (7894, &[0x00D4, 0x0303]),
    (7895, &[0x00F4, 0x0303]),
    (7896, &[0x1ECC, 0x0302]),
    (7897, &[0x1ECD, 0x0302]),
    (7898, &[0x01A0, 0x0301]),
    (7899, &[0x01A1, 0x0301]),
    (7900, &[0x01A0, 0x0300]),
    (7901, &[0x01A1, 0x0300]),
    (7902, &[0x01A0, 0x0309]),
    (7903, &[0x01A1, 0x0309]),
    (7904, &[0x01A0, 0x0303]),
    (7905, &[0x01A1, 0x0303]),
    (7906, &[0x01A0, 0x0323]),
    (7907, &[0x01A1, 0x0323]),
    (7908, &[0x0055, 0x0323]),
    (7909, &[0x0075, 0x0323]),
    (7910, &[0x0055, 0x0309]),
    (7911, &[0x0075, 0x0309]),
    (7912, &[0x01AF, 0x0301]),
    (7913, &[0x01B0, 0x0301]),
    (7914, &[0x01AF, 0x0300]),
    (7915, &[0x01B0, 0x0300]),
    (7916, &[0x01AF, 0x0309]),
    (7917, &[0x01B0, 0x0309]),
    (7918, &[0x01AF, 0x0303]),
    (7919, &[0x01B0, 0x0303]),
    (7920, &[0x01AF, 0x0323]),
    (7921, &[0x01B0, 0x0323]),
    (7922, &[0x0059, 0x0300]),
    (7923, &[0x0079, 0x0300]),
    (7924, &[0x0059, 0x0323]),
    (7925, &[0x0079, 0x0323]),
    (7926, &[0x0059, 0x0309]),
    (7927, &[0x0079, 0x0309]),
    (7928, &[0x0059, 0x0303]),
    (7929, &[0x0079, 0x0303]),
    (7936, &[0x03B1, 0x0313]),
    (7937, &[0x03B1, 0x0314]),
    (7938, &[0x1F00, 0x0300]),
    (7939, &[0x1F01, 0x0300]),
    (7940, &[0x1F00, 0x0301]),
    (7941, &[0x1F01, 0x0301]),
    (7942, &[0x1F00, 0x0342]),
    (7943, &[0x1F01, 0x0342]),
    (7944, &[0x0391, 0x0313]),
    (7945, &[0x0391, 0x0314]),
    (7946, &[0x1F08, 0x0300]),
    (7947, &[0x1F09, 0x0300]),
    (7948, &[0x1F08, 0x0301]),
    (7949, &[0x1F09, 0x0301]),
    (7950, &[0x1F08, 0x0342]),
    (7951, &[0x1F09, 0x0342]),
    (7952, &[0x03B5, 0x0313]),
    (7953, &[0x03B5, 0x0314]),
    (7954, &[0x1F10, 0x0300]),
    (7955, &[0x1F11, 0x0300]),
    (7956, &[0x1F10, 0x0301]),
    (7957, &[0x1F11, 0x0301]),
    (7960, &[0x0395, 0x0313]),
    (7961, &[0x0395, 0x0314]),
    (7962, &[0x1F18, 0x0300]),
    (7963, &[0x1F19, 0x0300]),
    (7964, &[0x1F18, 0x0301]),
    (7965, &[0x1F19, 0x0301]),
    (7968, &[0x03B7, 0x0313]),
    (7969, &[0x03B7, 0x0314]),
    (7970, &[0x1F20, 0x0300]),
    (7971, &[0x1F21, 0x0300]),
    (7972, &[0x1F20, 0x0301]),
    (7973, &[0x1F21, 0x0301]),
    (7974, &[0x1F20, 0x0342]),
    (7975, &[0x1F21, 0x0342]),
    (7976, &[0x0397, 0x0313]),
    (7977, &[0x0397, 0x0314]),
    (7978, &[0x1F28, 0x0300]),
    (7979, &[0x1F29, 0x0300]),
    (7980, &[0x1F28, 0x0301]),
    (7981, &[0x1F29, 0x0301]),
    (7982, &[0x1F28, 0x0342]),
    (7983, &[0x1F29, 0x0342]),
    (7984, &[0x03B9, 0x0313]),
    (7985, &[0x03B9, 0x0314]),
    (7986, &[0x1F30, 0x0300]),
    (7987, &[0x1F31, 0x0300]),
    (7988, &[0x1F30, 0x0301]),
    (7989, &[0x1F31, 0x0301]),
    (7990, &[0x1F30, 0x0342]),
    (7991, &[0x1F31, 0x0342]),
    (7992, &[0x0399, 0x0313]),
    (7993, &[0x0399, 0x0314]),
    (7994, &[0x1F38, 0x0300]),
    (7995, &[0x1F39, 0x0300]),
    (7996, &[0x1F38, 0x0301]),
    (7997, &[0x1F39, 0x0301]),
    (7998, &[0x1F38, 0x0342]),
    (7999, &[0x1F39, 0x0342]),
    (8000, &[0x03BF, 0x0313]),
    (8001, &[0x03BF, 0x0314]),
    (8002, &[0x1F40, 0x0300]),
    (8003, &[0x1F41, 0x0300]),
    (8004, &[0x1F40, 0x0301]),
    (8005, &[0x1F41, 0x0301]),
    (8008, &[0x039F, 0x0313]),
    (8009, &[0x039F, 0x0314]),
    (8010, &[0x1F48, 0x0300]),
    (8011, &[0x1F49, 0x0300]),
    (8012, &[0x1F48, 0x0301]),
    (8013, &[0x1F49, 0x0301]),
    (8016, &[0x03C5, 0x0313]),
    (8017, &[0x03C5, 0x0314]),
    (8018, &[0x1F50, 0x0300]),
    (8019, &[0x1F51, 0x0300]),
    (8020, &[0x1F50, 0x0301]),
    (8021, &[0x1F51, 0x0301]),
    (8022, &[0x1F50, 0x0342]),
    (8023, &[0x1F51, 0x0342]),
    (8025, &[0x03A5, 0x0314]),
    (8027, &[0x1F59, 0x0300]),
    (8029, &[0x1F59, 0x0301]),
    (8031, &[0x1F59, 0x0342]),
    (8032, &[0x03C9, 0x0313]),
    (8033, &[0x03C9, 0x0314]),
    (8034, &[0x1F60, 0x0300]),
    (8035, &[0x1F61, 0x0300]),
    (8036, &[0x1F60, 0x0301]),
    (8037, &[0x1F61, 0x0301]),
    (8038, &[0x1F60, 0x0342]),
    (8039, &[0x1F61, 0x0342]),
    (8040, &[0x03A9, 0x0313]),
    (8041, &[0x03A9, 0x0314]),
    (8042, &[0x1F68, 0x0300]),
    (8043, &[0x1F69, 0x0300]),
    (8044, &[0x1F68, 0x0301]),
    (8045, &[0x1F69, 0x0301]),
    (8046, &[0x1F68, 0x0342]),
    (8047, &[0x1F69, 0x0342]),
    (8048, &[0x03B1, 0x0300]),
    (8049, &[0x03AC]),
    (8050, &[0x03B5, 0x0300]),
    (8051, &[0x03AD]),
    (8052, &[0x03B7, 0x0300]),
    (8053, &[0x03AE]),
    (8054, &[0x03B9, 0x0300]),
    (8055, &[0x03AF]),
    (8056, &[0x03BF, 0x0300]),
    (8057, &[0x03CC]),
    (8058, &[0x03C5, 0x0300]),
    (8059, &[0x03CD]),
    (8060, &[0x03C9, 0x0300]),
    (8061, &[0x03CE]),
    (8064, &[0x1F00, 0x0345]),
    (8065, &[0x1F01, 0x0345]),
    (8066, &[0x1F02, 0x0345]),
    (8067, &[0x1F03, 0x0345]),
    (8068, &[0x1F04, 0x0345]),
    (8069, &[0x1F05, 0x0345]),
    (8070, &[0x1F06, 0x0345]),
    (8071, &[0x1F07, 0x0345]),
    (8072, &[0x1F08, 0x0345]),
    (8073, &[0x1F09, 0x0345]),
    (8074, &[0x1F0A, 0x0345]),
    (8075, &[0x1F0B, 0x0345]),
    (8076, &[0x1F0C, 0x0345]),
    (8077, &[0x1F0D, 0x0345]),
    (8078, &[0x1F0E, 0x0345]),
    (8079, &[0x1F0F, 0x0345]),
    (8080, &[0x1F20, 0x0345]),
    (8081, &[0x1F21, 0x0345]),
    (8082, &[0x1F22, 0x0345]),
    (8083, &[0x1F23, 0x0345]),
    (8084, &[0x1F24, 0x0345]),
    (8085, &[0x1F25, 0x0345]),
    (8086, &[0x1F26, 0x0345]),
    (8087, &[0x1F27, 0x0345]),
    (8088, &[0x1F28, 0x0345]),
    (8089, &[0x1F29, 0x0345]),
    (8090, &[0x1F2A, 0x0345]),
    (8091, &[0x1F2B, 0x0345]),
    (8092, &[0x1F2C, 0x0345]),
    (8093, &[0x1F2D, 0x0345]),
    (8094, &[0x1F2E, 0x0345]),
    (8095, &[0x1F2F, 0x0345]),
    (8096, &[0x1F60, 0x0345]),
    (8097, &[0x1F61, 0x0345]),
    (8098, &[0x1F62, 0x0345]),
    (8099, &[0x1F63, 0x0345]),
    (8100, &[0x1F64, 0x0345]),
    (8101, &[0x1F65, 0x0345]),
    (8102, &[0x1F66, 0x0345]),
    (8103, &[0x1F67, 0x0345]),
    (8104, &[0x1F68, 0x0345]),
    (8105, &[0x1F69, 0x0345]),
    (8106, &[0x1F6A, 0x0345]),
    (8107, &[0x1F6B, 0x0345]),
    (8108, &[0x1F6C, 0x0345]),
    (8109, &[0x1F6D, 0x0345]),
    (8110, &[0x1F6E, 0x0345]),
    (8111, &[0x1F6F, 0x0345]),
    (8112, &[0x03B1, 0x0306]),
    (8113, &[0x03B1, 0x0304]),
    (8114, &[0x1F70, 0x0345]),
    (8115, &[0x03B1, 0x0345]),
    (8116, &[0x03AC, 0x0345]),
    (8118, &[0x03B1, 0x0342]),
    (8119, &[0x1FB6, 0x0345]),
    (8120, &[0x0391, 0x0306]),
    (8121, &[0x0391, 0x0304]),
    (8122, &[0x0391, 0x0300]),
    (8123, &[0x0386]),
    (8124, &[0x0391, 0x0345]),
    (8126, &[0x03B9]),
    (8129, &[0x00A8, 0x0342]),
    (8130, &[0x1F74, 0x0345]),
    (8131, &[0x03B7, 0x0345]),
    (8132, &[0x03AE, 0x0345]),
    (8134, &[0x03B7, 0x0342]),
    (8135, &[0x1FC6, 0x0345]),
    (8136, &[0x0395, 0x0300]),
    (8137, &[0x0388]),
    (8138, &[0x0397, 0x0300]),
    (8139, &[0x0389]),
    (8140, &[0x0397, 0x0345]),
    (8141, &[0x1FBF, 0x0300]),
    (8142, &[0x1FBF, 0x0301]),
    (8143, &[0x1FBF, 0x0342]),
    (8144, &[0x03B9, 0x0306]),
    (8145, &[0x03B9, 0x0304]),
    (8146, &[0x03CA, 0x0300]),
    (8147, &[0x0390]),
    (8150, &[0x03B9, 0x0342]),
    (8151, &[0x03CA, 0x0342]),
    (8152, &[0x0399, 0x0306]),
    (8153, &[0x0399, 0x0304]),
    (8154, &[0x0399, 0x0300]),
    (8155, &[0x038A]),
    (8157, &[0x1FFE, 0x0300]),
    (8158, &[0x1FFE, 0x0301]),
    (8159, &[0x1FFE, 0x0342]),
    (8160, &[0x03C5, 0x0306]),
    (8161, &[0x03C5, 0x0304]),
    (8162, &[0x03CB, 0x0300]),
    (8163, &[0x03B0]),
    (8164, &[0x03C1, 0x0313]),
    (8165, &[0x03C1, 0x0314]),
    (8166, &[0x03C5, 0x0342]),
    (8167, &[0x03CB, 0x0342]),
    (8168, &[0x03A5, 0x0306]),
    (8169, &[0x03A5, 0x0304]),
    (8170, &[0x03A5, 0x0300]),
    (8171, &[0x038E]),
    (8172, &[0x03A1, 0x0314]),
    (8173, &[0x00A8, 0x0300]),
    (8174, &[0x0385]),
    (8175, &[0x0060]),
    (8178, &[0x1F7C, 0x0345]),
    (8179, &[0x03C9, 0x0345]),
    (8180, &[0x03CE, 0x0345]),
    (8182, &[0x03C9, 0x0342]),
    (8183, &[0x1FF6, 0x0345]),
    (8184, &[0x039F, 0x0300]),
    (8185, &[0x038C]),
    (8186, &[0x03A9, 0x0300]),
    (8187, &[0x038F]),
    (8188, &[0x03A9, 0x0345]),
    (8189, &[0x00B4]),
    (8192, &[0x2002]),
    (8193, &[0x2003]),
    (8486, &[0x03A9]),
    (8490, &[0x004B]),
    (8491, &[0x00C5]),
    (8602, &[0x2190, 0x0338]),
    (8603, &[0x2192, 0x0338]),
    (8622, &[0x2194, 0x0338]),
    (8653, &[0x21D0, 0x0338]),
    (8654, &[0x21D4, 0x0338]),
    (8655, &[0x21D2, 0x0338]),
    (8708, &[0x2203, 0x0338]),
    (8713, &[0x2208, 0x0338]),
    (8716, &[0x220B, 0x0338]),
    (8740, &[0x2223, 0x0338]),
    (8742, &[0x2225, 0x0338]),
    (8769, &[0x223C, 0x0338]),
    (8772, &[0x2243, 0x0338]),
    (8775, &[0x2245, 0x0338]),
    (8777, &[0x2248, 0x0338]),
    (8800, &[0x003D, 0x0338]),
    (8802, &[0x2261, 0x0338]),
    (8813, &[0x224D, 0x0338]),
    (8814, &[0x003C, 0x0338]),
    (8815, &[0x003E, 0x0338]),
    (8816, &[0x2264, 0x0338]),
    (8817, &[0x2265, 0x0338]),
    (8820, &[0x2272, 0x0338]),
    (8821, &[0x2273, 0x0338]),
    (8824, &[0x2276, 0x0338]),
    (8825, &[0x2277, 0x0338]),
    (8832, &[0x227A, 0x0338]),
    (8833, &[0x227B, 0x0338]),
    (8836, &[0x2282, 0x0338]),
    (8837, &[0x2283, 0x0338]),
    (8840, &[0x2286, 0x0338]),
    (8841, &[0x2287, 0x0338]),
    (8876, &[0x22A2, 0x0338]),
    (8877, &[0x22A8, 0x0338]),
    (8878, &[0x22A9, 0x0338]),
    (8879, &[0x22AB, 0x0338]),
    (8928, &[0x227C, 0x0338]),
    (8929, &[0x227D, 0x0338]),
    (8930, &[0x2291, 0x0338]),
    (8931, &[0x2292, 0x0338]),
    (8938, &[0x22B2, 0x0338]),
    (8939, &[0x22B3, 0x0338]),
    (8940, &[0x22B4, 0x0338]),
    (8941, &[0x22B5, 0x0338]),
    (9001, &[0x3008]),
    (9002, &[0x3009]),
    (10972, &[0x2ADD, 0x0338]),
    (12364, &[0x304B, 0x3099]),
    (12366, &[0x304D, 0x3099]),
    (12368, &[0x304F, 0x3099]),
    (12370, &[0x3051, 0x3099]),
    (12372, &[0x3053, 0x3099]),
    (12374, &[0x3055, 0x3099]),
    (12376, &[0x3057, 0x3099]),
    (12378, &[0x3059, 0x3099]),
    (12380, &[0x305B, 0x3099]),
    (12382, &[0x305D, 0x3099]),
    (12384, &[0x305F, 0x3099]),
    (12386, &[0x3061, 0x3099]),
    (12389, &[0x3064, 0x3099]),
    (12391, &[0x3066, 0x3099]),
    (12393, &[0x3068, 0x3099]),
    (12400, &[0x306F, 0x3099]),
    (12401, &[0x306F, 0x309A]),
    (12403, &[0x3072, 0x3099]),
    (12404, &[0x3072, 0x309A]),
    (12406, &[0x3075, 0x3099]),
    (12407, &[0x3075, 0x309A]),
    (12409, &[0x3078, 0x3099]),
    (12410, &[0x3078, 0x309A]),
    (12412, &[0x307B, 0x3099]),
    (12413, &[0x307B, 0x309A]),
    (12436, &[0x3046, 0x3099]),
    (12446, &[0x309D, 0x3099]),
    (12460, &[0x30AB, 0x3099]),
    (12462, &[0x30AD, 0x3099]),
    (12464, &[0x30AF, 0x3099]),
    (12466, &[0x30B1, 0x3099]),
    (12468, &[0x30B3, 0x3099]),
    (12470, &[0x30B5, 0x3099]),
    (12472, &[0x30B7, 0x3099]),
    (12474, &[0x30B9, 0x3099]),
    (12476, &[0x30BB, 0x3099]),
    (12478, &[0x30BD, 0x3099]),
    (12480, &[0x30BF, 0x3099]),
    (12482, &[0x30C1, 0x3099]),
    (12485, &[0x30C4, 0x3099]),
    (12487, &[0x30C6, 0x3099]),
    (12489, &[0x30C8, 0x3099]),
    (12496, &[0x30CF, 0x3099]),
    (12497, &[0x30CF, 0x309A]),
    (12499, &[0x30D2, 0x3099]),
    (12500, &[0x30D2, 0x309A]),
    (12502, &[0x30D5, 0x3099]),
    (12503, &[0x30D5, 0x309A]),
    (12505, &[0x30D8, 0x3099]),
    (12506, &[0x30D8, 0x309A]),
    (12508, &[0x30DB, 0x3099]),
    (12509, &[0x30DB, 0x309A]),
    (12532, &[0x30A6, 0x3099]),
    (12535, &[0x30EF, 0x3099]),
    (12536, &[0x30F0, 0x3099]),
    (12537, &[0x30F1, 0x3099]),
    (12538, &[0x30F2, 0x3099]),
    (12542, &[0x30FD, 0x3099]),
    (63744, &[0x8C48]),
    (63745, &[0x66F4]),
    (63746, &[0x8ECA]),
    (63747, &[0x8CC8]),
    (63748, &[0x6ED1]),
    (63749, &[0x4E32]),
    (63750, &[0x53E5]),
    (63751, &[0x9F9C]),
    (63752, &[0x9F9C]),
    (63753, &[0x5951]),
    (63754, &[0x91D1]),
    (63755, &[0x5587]),
    (63756, &[0x5948]),
    (63757, &[0x61F6]),
    (63758, &[0x7669]),
    (63759, &[0x7F85]),
    (63760, &[0x863F]),
    (63761, &[0x87BA]),
    (63762, &[0x88F8]),
    (63763, &[0x908F]),
    (63764, &[0x6A02]),
    (63765, &[0x6D1B]),
    (63766, &[0x70D9]),
    (63767, &[0x73DE]),
    (63768, &[0x843D]),
    (63769, &[0x916A]),
    (63770, &[0x99F1]),
    (63771, &[0x4E82]),
    (63772, &[0x5375]),
    (63773, &[0x6B04]),
    (63774, &[0x721B]),
    (63775, &[0x862D]),
    (63776, &[0x9E1E]),
    (63777, &[0x5D50]),
    (63778, &[0x6FEB]),
    (63779, &[0x85CD]),
    (63780, &[0x8964]),
    (63781, &[0x62C9]),
    (63782, &[0x81D8]),
    (63783, &[0x881F]),
    (63784, &[0x5ECA]),
    (63785, &[0x6717]),
    (63786, &[0x6D6A]),
    (63787, &[0x72FC]),
    (63788, &[0x90CE]),
    (63789, &[0x4F86]),
    (63790, &[0x51B7]),
    (63791, &[0x52DE]),
    (63792, &[0x64C4]),
    (63793, &[0x6AD3]),
    (63794, &[0x7210]),
    (63795, &[0x76E7]),
    (63796, &[0x8001]),
    (63797, &[0x8606]),
    (63798, &[0x865C]),
    (63799, &[0x8DEF]),
    (63800, &[0x9732]),
    (63801, &[0x9B6F]),
    (63802, &[0x9DFA]),
    (63803, &[0x788C]),
    (63804, &[0x797F]),
    (63805, &[0x7DA0]),
    (63806, &[0x83C9]),
    (63807, &[0x9304]),
    (63808, &[0x9E7F]),
    (63809, &[0x8AD6]),
    (63810, &[0x58DF]),
    (63811, &[0x5F04]),
    (63812, &[0x7C60]),
    (63813, &[0x807E]),
    (63814, &[0x7262]),
    (63815, &[0x78CA]),
    (63816, &[0x8CC2]),
    (63817, &[0x96F7]),
    (63818, &[0x58D8]),
    (63819, &[0x5C62]),
    (63820, &[0x6A13]),
    (63821, &[0x6DDA]),
    (63822, &[0x6F0F]),
    (63823, &[0x7D2F]),
    (63824, &[0x7E37]),
    (63825, &[0x964B]),
    (63826, &[0x52D2]),
    (63827, &[0x808B]),
    (63828, &[0x51DC]),
    (63829, &[0x51CC]),
    (63830, &[0x7A1C]),
    (63831, &[0x7DBE]),
    (63832, &[0x83F1]),
    (63833, &[0x9675]),
    (63834, &[0x8B80]),
    (63835, &[0x62CF]),
    (63836, &[0x6A02]),
    (63837, &[0x8AFE]),
    (63838, &[0x4E39]),
    (63839, &[0x5BE7]),
    (63840, &[0x6012]),
    (63841, &[0x7387]),
    (63842, &[0x7570]),
    (63843, &[0x5317]),
    (63844, &[0x78FB]),
    (63845, &[0x4FBF]),
    (63846, &[0x5FA9]),
    (63847, &[0x4E0D]),
    (63848, &[0x6CCC]),
    (63849, &[0x6578]),
    (63850, &[0x7D22]),
    (63851, &[0x53C3]),
    (63852, &[0x585E]),
    (63853, &[0x7701]),
    (63854, &[0x8449]),
    (63855, &[0x8AAA]),
    (63856, &[0x6BBA]),
    (63857, &[0x8FB0]),
    (63858, &[0x6C88]),
    (63859, &[0x62FE]),
    (63860, &[0x82E5]),
    (63861, &[0x63A0]),
    (63862, &[0x7565]),
    (63863, &[0x4EAE]),
    (63864, &[0x5169]),
    (63865, &[0x51C9]),
    (63866, &[0x6881]),
    (63867, &[0x7CE7]),
    (63868, &[0x826F]),
    (63869, &[0x8AD2]),
    (63870, &[0x91CF]),
    (63871, &[0x52F5]),
    (63872, &[0x5442]),
    (63873, &[0x5973]),
    (63874, &[0x5EEC]),
    (63875, &[0x65C5]),
    (63876, &[0x6FFE]),
    (63877, &[0x792A]),
    (63878, &[0x95AD]),
    (63879, &[0x9A6A]),
    (63880, &[0x9E97]),
    (63881, &[0x9ECE]),
    (63882, &[0x529B]),
    (63883, &[0x66C6]),
    (63884, &[0x6B77]),
    (63885, &[0x8F62]),
    (63886, &[0x5E74]),
    (63887, &[0x6190]),
    (63888, &[0x6200]),
    (63889, &[0x649A]),
    (63890, &[0x6F23]),
    (63891, &[0x7149]),
    (63892, &[0x7489]),
    (63893, &[0x79CA]),
    (63894, &[0x7DF4]),
    (63895, &[0x806F]),
    (63896, &[0x8F26]),
    (63897, &[0x84EE]),
    (63898, &[0x9023]),
    (63899, &[0x934A]),
    (63900, &[0x5217]),
    (63901, &[0x52A3]),
    (63902, &[0x54BD]),
    (63903, &[0x70C8]),
    (63904, &[0x88C2]),
    (63905, &[0x8AAA]),
    (63906, &[0x5EC9]),
    (63907, &[0x5FF5]),
    (63908, &[0x637B]),
    (63909, &[0x6BAE]),
    (63910, &[0x7C3E]),
    (63911, &[0x7375]),
    (63912, &[0x4EE4]),
    (63913, &[0x56F9]),
    (63914, &[0x5BE7]),
    (63915, &[0x5DBA]),
    (63916, &[0x601C]),
    (63917, &[0x73B2]),
    (63918, &[0x7469]),
    (63919, &[0x7F9A]),
    (63920, &[0x8046]),
    (63921, &[0x9234]),
    (63922, &[0x96F6]),
    (63923, &[0x9748]),
    (63924, &[0x9818]),
    (63925, &[0x4F8B]),
    (63926, &[0x79AE]),
    (63927, &[0x91B4]),
    (63928, &[0x96B8]),
    (63929, &[0x60E1]),
    (63930, &[0x4E86]),
    (63931, &[0x50DA]),
    (63932, &[0x5BEE]),
    (63933, &[0x5C3F]),
    (63934, &[0x6599]),
    (63935, &[0x6A02]),
    (63936, &[0x71CE]),
    (63937, &[0x7642]),
    (63938, &[0x84FC]),
    (63939, &[0x907C]),
    (63940, &[0x9F8D]),
    (63941, &[0x6688]),
    (63942, &[0x962E]),
    (63943, &[0x5289]),
    (63944, &[0x677B]),
    (63945, &[0x67F3]),
    (63946, &[0x6D41]),
    (63947, &[0x6E9C]),
    (63948, &[0x7409]),
    (63949, &[0x7559]),
    (63950, &[0x786B]),
    (63951, &[0x7D10]),
    (63952, &[0x985E]),
    (63953, &[0x516D]),
    (63954, &[0x622E]),
    (63955, &[0x9678]),
    (63956, &[0x502B]),
    (63957, &[0x5D19]),
    (63958, &[0x6DEA]),
    (63959, &[0x8F2A]),
    (63960, &[0x5F8B]),
    (63961, &[0x6144]),
    (63962, &[0x6817]),
    (63963, &[0x7387]),
    (63964, &[0x9686]),
    (63965, &[0x5229]),
    (63966, &[0x540F]),
    (63967, &[0x5C65]),
    (63968, &[0x6613]),
    (63969, &[0x674E]),
    (63970, &[0x68A8]),
    (63971, &[0x6CE5]),
    (63972, &[0x7406]),
    (63973, &[0x75E2]),
    (63974, &[0x7F79]),
    (63975, &[0x88CF]),
    (63976, &[0x88E1]),
    (63977, &[0x91CC]),
    (63978, &[0x96E2]),
    (63979, &[0x533F]),
    (63980, &[0x6EBA]),
    (63981, &[0x541D]),
    (63982, &[0x71D0]),
    (63983, &[0x7498]),
    (63984, &[0x85FA]),
    (63985, &[0x96A3]),
    (63986, &[0x9C57]),
    (63987, &[0x9E9F]),
    (63988, &[0x6797]),
    (63989, &[0x6DCB]),
    (63990, &[0x81E8]),
    (63991, &[0x7ACB]),
    (63992, &[0x7B20]),
    (63993, &[0x7C92]),
    (63994, &[0x72C0]),
    (63995, &[0x7099]),
    (63996, &[0x8B58]),
    (63997, &[0x4EC0]),
    (63998, &[0x8336]),
    (63999, &[0x523A]),
    (64000, &[0x5207]),
    (64001, &[0x5EA6]),
    (64002, &[0x62D3]),
    (64003, &[0x7CD6]),
    (64004, &[0x5B85]),
    (64005, &[0x6D1E]),
    (64006, &[0x66B4]),
    (64007, &[0x8F3B]),
    (64008, &[0x884C]),
    (64009, &[0x964D]),
    (64010, &[0x898B]),
    (64011, &[0x5ED3]),
    (64012, &[0x5140]),
    (64013, &[0x55C0]),
    (64016, &[0x585A]),
    (64018, &[0x6674]),
    (64021, &[0x51DE]),
    (64022, &[0x732A]),
    (64023, &[0x76CA]),
    (64024, &[0x793C]),
    (64025, &[0x795E]),
    (64026, &[0x7965]),
    (64027, &[0x798F]),
    (64028, &[0x9756]),
    (64029, &[0x7CBE]),
    (64030, &[0x7FBD]),
    (64032, &[0x8612]),
    (64034, &[0x8AF8]),
    (64037, &[0x9038]),
    (64038, &[0x90FD]),
    (64042, &[0x98EF]),
    (64043, &[0x98FC]),
    (64044, &[0x9928]),
    (64045, &[0x9DB4]),
    (64046, &[0x90DE]),
    (64047, &[0x96B7]),
    (64048, &[0x4FAE]),
    (64049, &[0x50E7]),
    (64050, &[0x514D]),
    (64051, &[0x52C9]),
    (64052, &[0x52E4]),
    (64053, &[0x5351]),
    (64054, &[0x559D]),
    (64055, &[0x5606]),
    (64056, &[0x5668]),
    (64057, &[0x5840]),
    (64058, &[0x58A8]),
    (64059, &[0x5C64]),
    (64060, &[0x5C6E]),
    (64061, &[0x6094]),
    (64062, &[0x6168]),
    (64063, &[0x618E]),
    (64064, &[0x61F2]),
    (64065, &[0x654F]),
    (64066, &[0x65E2]),
    (64067, &[0x6691]),
    (64068, &[0x6885]),
    (64069, &[0x6D77]),
    (64070, &[0x6E1A]),
    (64071, &[0x6F22]),
    (64072, &[0x716E]),
    (64073, &[0x722B]),
    (64074, &[0x7422]),
    (64075, &[0x7891]),
    (64076, &[0x793E]),
    (64077, &[0x7949]),
    (64078, &[0x7948]),
    (64079, &[0x7950]),
    (64080, &[0x7956]),
    (64081, &[0x795D]),
    (64082, &[0x798D]),
    (64083, &[0x798E]),
    (64084, &[0x7A40]),
    (64085, &[0x7A81]),
    (64086, &[0x7BC0]),
    (64087, &[0x7DF4]),
    (64088, &[0x7E09]),
    (64089, &[0x7E41]),
    (64090, &[0x7F72]),
    (64091, &[0x8005]),
    (64092, &[0x81ED]),
    (64093, &[0x8279]),
    (64094, &[0x8279]),
    (64095, &[0x8457]),
    (64096, &[0x8910]),
    (64097, &[0x8996]),
    (64098, &[0x8B01]),
    (64099, &[0x8B39]),
    (64100, &[0x8CD3]),
    (64101, &[0x8D08]),
    (64102, &[0x8FB6]),
    (64103, &[0x9038]),
    (64104, &[0x96E3]),
    (64105, &[0x97FF]),
    (64106, &[0x983B]),
    (64107, &[0x6075]),
    (64108, &[0x242EE]),
    (64109, &[0x8218]),
    (64112, &[0x4E26]),
    (64113, &[0x51B5]),
    (64114, &[0x5168]),
    (64115, &[0x4F80]),
    (64116, &[0x5145]),
    (64117, &[0x5180]),
    (64118, &[0x52C7]),
    (64119, &[0x52FA]),
    (64120, &[0x559D]),
    (64121, &[0x5555]),
    (64122, &[0x5599]),
    (64123, &[0x55E2]),
    (64124, &[0x585A]),
    (64125, &[0x58B3]),
    (64126, &[0x5944]),
    (64127, &[0x5954]),
    (64128, &[0x5A62]),
    (64129, &[0x5B28]),
    (64130, &[0x5ED2]),
    (64131, &[0x5ED9]),
    (64132, &[0x5F69]),
    (64133, &[0x5FAD]),
    (64134, &[0x60D8]),
    (64135, &[0x614E]),
    (64136, &[0x6108]),
    (64137, &[0x618E]),
    (64138, &[0x6160]),
    (64139, &[0x61F2]),
    (64140, &[0x6234]),
    (64141, &[0x63C4]),
    (64142, &[0x641C]),
    (64143, &[0x6452]),
    (64144, &[0x6556]),
    (64145, &[0x6674]),
    (64146, &[0x6717]),
    (64147, &[0x671B]),
    (64148, &[0x6756]),
    (64149, &[0x6B79]),
    (64150, &[0x6BBA]),
    (64151, &[0x6D41]),
    (64152, &[0x6EDB]),
    (64153, &[0x6ECB]),
    (64154, &[0x6F22]),
    (64155, &[0x701E]),
    (64156, &[0x716E]),
    (64157, &[0x77A7]),
    (64158, &[0x7235]),
    (64159, &[0x72AF]),
    (64160, &[0x732A]),
    (64161, &[0x7471]),
    (64162, &[0x7506]),
    (64163, &[0x753B]),
    (64164, &[0x761D]),
    (64165, &[0x761F]),
    (64166, &[0x76CA]),
    (64167, &[0x76DB]),
    (64168, &[0x76F4]),
    (64169, &[0x774A]),
    (64170, &[0x7740]),
    (64171, &[0x78CC]),
    (64172, &[0x7AB1]),
    (64173, &[0x7BC0]),
    (64174, &[0x7C7B]),
    (64175, &[0x7D5B]),
    (64176, &[0x7DF4]),
    (64177, &[0x7F3E]),
    (64178, &[0x8005]),
    (64179, &[0x8352]),
    (64180, &[0x83EF]),
    (64181, &[0x8779]),
    (64182, &[0x8941]),
    (64183, &[0x8986]),
    (64184, &[0x8996]),
    (64185, &[0x8ABF]),
    (64186, &[0x8AF8]),
    (64187, &[0x8ACB]),
    (64188, &[0x8B01]),
    (64189, &[0x8AFE]),
    (64190, &[0x8AED]),
    (64191, &[0x8B39]),
    (64192, &[0x8B8A]),
    (64193, &[0x8D08]),
    (64194, &[0x8F38]),
    (64195, &[0x9072]),
    (64196, &[0x9199]),
    (64197, &[0x9276]),
    (64198, &[0x967C]),
    (64199, &[0x96E3]),
    (64200, &[0x9756]),
    (64201, &[0x97DB]),
    (64202, &[0x97FF]),
    (64203, &[0x980B]),
    (64204, &[0x983B]),
    (64205, &[0x9B12]),
    (64206, &[0x9F9C]),
    (64207, &[0x2284A]),
    (64208, &[0x22844]),
    (64209, &[0x233D5]),
    (64210, &[0x3B9D]),
    (64211, &[0x4018]),
    (64212, &[0x4039]),
    (64213, &[0x25249]),
    (64214, &[0x25CD0]),
    (64215, &[0x27ED3]),
    (64216, &[0x9F43]),
    (64217, &[0x9F8E]),
    (64285, &[0x05D9, 0x05B4]),
    (64287, &[0x05F2, 0x05B7]),
    (64298, &[0x05E9, 0x05C1]),
    (64299, &[0x05E9, 0x05C2]),
    (64300, &[0xFB49, 0x05C1]),
    (64301, &[0xFB49, 0x05C2]),
    (64302, &[0x05D0, 0x05B7]),
    (64303, &[0x05D0, 0x05B8]),
    (64304, &[0x05D0, 0x05BC]),
    (64305, &[0x05D1, 0x05BC]),
    (64306, &[0x05D2, 0x05BC]),
    (64307, &[0x05D3, 0x05BC]),
    (64308, &[0x05D4, 0x05BC]),
    (64309, &[0x05D5, 0x05BC]),
    (64310, &[0x05D6, 0x05BC]),
    (64312, &[0x05D8, 0x05BC]),
    (64313, &[0x05D9, 0x05BC]),
    (64314, &[0x05DA, 0x05BC]),
    (64315, &[0x05DB, 0x05BC]),
    (64316, &[0x05DC, 0x05BC]),
    (64318, &[0x05DE, 0x05BC]),
    (64320, &[0x05E0, 0x05BC]),
    (64321, &[0x05E1, 0x05BC]),
    (64323, &[0x05E3, 0x05BC]),
    (64324, &[0x05E4, 0x05BC]),
    (64326, &[0x05E6, 0x05BC]),
    (64327, &[0x05E7, 0x05BC]),
    (64328, &[0x05E8, 0x05BC]),
    (64329, &[0x05E9, 0x05BC]),
    (64330, &[0x05EA, 0x05BC]),
    (64331, &[0x05D5, 0x05B9]),
    (64332, &[0x05D1, 0x05BF]),
    (64333, &[0x05DB, 0x05BF]),
    (64334, &[0x05E4, 0x05BF]),
    (67017, &[0x105D2, 0x0307]),
    (67044, &[0x105DA, 0x0307]),
    (69786, &[0x11099, 0x110BA]),
    (69788, &[0x1109B, 0x110BA]),
    (69803, &[0x110A5, 0x110BA]),
    (69934, &[0x11131, 0x11127]),
    (69935, &[0x11132, 0x11127]),
    (70475, &[0x11347, 0x1133E]),
    (70476, &[0x11347, 0x11357]),
    (70531, &[0x11382, 0x113C9]),
    (70533, &[0x11384, 0x113BB]),
    (70542, &[0x1138B, 0x113C2]),
    (70545, &[0x11390, 0x113C9]),
    (70597, &[0x113C2, 0x113C2]),
    (70599, &[0x113C2, 0x113B8]),
    (70600, &[0x113C2, 0x113C9]),
    (70843, &[0x114B9, 0x114BA]),
    (70844, &[0x114B9, 0x114B0]),
    (70846, &[0x114B9, 0x114BD]),
    (71098, &[0x115B8, 0x115AF]),
    (71099, &[0x115B9, 0x115AF]),
    (71992, &[0x11935, 0x11930]),
    (90401, &[0x1611E, 0x1611E]),
    (90402, &[0x1611E, 0x16129]),
    (90403, &[0x1611E, 0x1611F]),
    (90404, &[0x16129, 0x1611F]),
    (90405, &[0x1611E, 0x16120]),
    (90406, &[0x16121, 0x1611F]),
    (90407, &[0x16122, 0x1611F]),
    (90408, &[0x16121, 0x16120]),
    (93544, &[0x16D67, 0x16D67]),
    (93545, &[0x16D63, 0x16D67]),
    (93546, &[0x16D69, 0x16D67]),
    (119134, &[0x1D157, 0x1D165]),
    (119135, &[0x1D158, 0x1D165]),
    (119136, &[0x1D15F, 0x1D16E]),
    (119137, &[0x1D15F, 0x1D16F]),
    (119138, &[0x1D15F, 0x1D170]),
    (119139, &[0x1D15F, 0x1D171]),
    (119140, &[0x1D15F, 0x1D172]),
    (119227, &[0x1D1B9, 0x1D165]),
    (119228, &[0x1D1BA, 0x1D165]),
    (119229, &[0x1D1BB, 0x1D16E]),
    (119230, &[0x1D1BC, 0x1D16E]),
    (119231, &[0x1D1BB, 0x1D16F]),
    (119232, &[0x1D1BC, 0x1D16F]),
    (194560, &[0x4E3D]),
    (194561, &[0x4E38]),
    (194562, &[0x4E41]),
    (194563, &[0x20122]),
    (194564, &[0x4F60]),
    (194565, &[0x4FAE]),
    (194566, &[0x4FBB]),
    (194567, &[0x5002]),
    (194568, &[0x507A]),
    (194569, &[0x5099]),
    (194570, &[0x50E7]),
    (194571, &[0x50CF]),
    (194572, &[0x349E]),
    (194573, &[0x2063A]),
    (194574, &[0x514D]),
    (194575, &[0x5154]),
    (194576, &[0x5164]),
    (194577, &[0x5177]),
    (194578, &[0x2051C]),
    (194579, &[0x34B9]),
    (194580, &[0x5167]),
    (194581, &[0x518D]),
    (194582, &[0x2054B]),
    (194583, &[0x5197]),
    (194584, &[0x51A4]),
    (194585, &[0x4ECC]),
    (194586, &[0x51AC]),
    (194587, &[0x51B5]),
    (194588, &[0x291DF]),
    (194589, &[0x51F5]),
    (194590, &[0x5203]),
    (194591, &[0x34DF]),
    (194592, &[0x523B]),
    (194593, &[0x5246]),
    (194594, &[0x5272]),
    (194595, &[0x5277]),
    (194596, &[0x3515]),
    (194597, &[0x52C7]),
    (194598, &[0x52C9]),
    (194599, &[0x52E4]),
    (194600, &[0x52FA]),
    (194601, &[0x5305]),
    (194602, &[0x5306]),
    (194603, &[0x5317]),
    (194604, &[0x5349]),
    (194605, &[0x5351]),
    (194606, &[0x535A]),
    (194607, &[0x5373]),
    (194608, &[0x537D]),
    (194609, &[0x537F]),
    (194610, &[0x537F]),
    (194611, &[0x537F]),
    (194612, &[0x20A2C]),
    (194613, &[0x7070]),
    (194614, &[0x53CA]),
    (194615, &[0x53DF]),
    (194616, &[0x20B63]),
    (194617, &[0x53EB]),
    (194618, &[0x53F1]),
    (194619, &[0x5406]),
    (194620, &[0x549E]),
    (194621, &[0x5438]),
    (194622, &[0x5448]),
    (194623, &[0x5468]),
    (194624, &[0x54A2]),
    (194625, &[0x54F6]),
    (194626, &[0x5510]),
    (194627, &[0x5553]),
    (194628, &[0x5563]),
    (194629, &[0x5584]),
    (194630, &[0x5584]),
    (194631, &[0x5599]),
    (194632, &[0x55AB]),
    (194633, &[0x55B3]),
    (194634, &[0x55C2]),
    (194635, &[0x5716]),
    (194636, &[0x5606]),
    (194637, &[0x5717]),
    (194638, &[0x5651]),
    (194639, &[0x5674]),
    (194640, &[0x5207]),
    (194641, &[0x58EE]),
    (194642, &[0x57CE]),
    (194643, &[0x57F4]),
    (194644, &[0x580D]),
    (194645, &[0x578B]),
    (194646, &[0x5832]),
    (194647, &[0x5831]),
    (194648, &[0x58AC]),
    (194649, &[0x214E4]),
    (194650, &[0x58F2]),
    (194651, &[0x58F7]),
    (194652, &[0x5906]),
    (194653, &[0x591A]),
    (194654, &[0x5922]),
    (194655, &[0x5962]),
    (194656, &[0x216A8]),
    (194657, &[0x216EA]),
    (194658, &[0x59EC]),
    (194659, &[0x5A1B]),
    (194660, &[0x5A27]),
    (194661, &[0x59D8]),
    (194662, &[0x5A66]),
    (194663, &[0x36EE]),
    (194664, &[0x36FC]),
    (194665, &[0x5B08]),
    (194666, &[0x5B3E]),
    (194667, &[0x5B3E]),
    (194668, &[0x219C8]),
    (194669, &[0x5BC3]),
    (194670, &[0x5BD8]),
    (194671, &[0x5BE7]),
    (194672, &[0x5BF3]),
    (194673, &[0x21B18]),
    (194674, &[0x5BFF]),
    (194675, &[0x5C06]),
    (194676, &[0x5F53]),
    (194677, &[0x5C22]),
    (194678, &[0x3781]),
    (194679, &[0x5C60]),
    (194680, &[0x5C6E]),
    (194681, &[0x5CC0]),
    (194682, &[0x5C8D]),
    (194683, &[0x21DE4]),
    (194684, &[0x5D43]),
    (194685, &[0x21DE6]),
    (194686, &[0x5D6E]),
    (194687, &[0x5D6B]),
    (194688, &[0x5D7C]),
    (194689, &[0x5DE1]),
    (194690, &[0x5DE2]),
    (194691, &[0x382F]),
    (194692, &[0x5DFD]),
    (194693, &[0x5E28]),
    (194694, &[0x5E3D]),
    (194695, &[0x5E69]),
    (194696, &[0x3862]),
    (194697, &[0x22183]),
    (194698, &[0x387C]),
    (194699, &[0x5EB0]),
    (194700, &[0x5EB3]),
    (194701, &[0x5EB6]),
    (194702, &[0x5ECA]),
    (194703, &[0x2A392]),
    (194704, &[0x5EFE]),
    (194705, &[0x22331]),
    (194706, &[0x22331]),
    (194707, &[0x8201]),
    (194708, &[0x5F22]),
    (194709, &[0x5F22]),
    (194710, &[0x38C7]),
    (194711, &[0x232B8]),
    (194712, &[0x261DA]),
    (194713, &[0x5F62]),
    (194714, &[0x5F6B]),
    (194715, &[0x38E3]),
    (194716, &[0x5F9A]),
    (194717, &[0x5FCD]),
    (194718, &[0x5FD7]),
    (194719, &[0x5FF9]),
    (194720, &[0x6081]),
    (194721, &[0x393A]),
    (194722, &[0x391C]),
    (194723, &[0x6094]),
    (194724, &[0x226D4]),
    (194725, &[0x60C7]),
    (194726, &[0x6148]),
    (194727, &[0x614C]),
    (194728, &[0x614E]),
    (194729, &[0x614C]),
    (194730, &[0x617A]),
    (194731, &[0x618E]),
    (194732, &[0x61B2]),
    (194733, &[0x61A4]),
    (194734, &[0x61AF]),
    (194735, &[0x61DE]),
    (194736, &[0x61F2]),
    (194737, &[0x61F6]),
    (194738, &[0x6210]),
    (194739, &[0x621B]),
    (194740, &[0x625D]),
    (194741, &[0x62B1]),
    (194742, &[0x62D4]),
    (194743, &[0x6350]),
    (194744, &[0x22B0C]),
    (194745, &[0x633D]),
    (194746, &[0x62FC]),
    (194747, &[0x6368]),
    (194748, &[0x6383]),
    (194749, &[0x63E4]),
    (194750, &[0x22BF1]),
    (194751, &[0x6422]),
    (194752, &[0x63C5]),
    (194753, &[0x63A9]),
    (194754, &[0x3A2E]),
    (194755, &[0x6469]),
    (194756, &[0x647E]),
    (194757, &[0x649D]),
    (194758, &[0x6477]),
    (194759, &[0x3A6C]),
    (194760, &[0x654F]),
    (194761, &[0x656C]),
    (194762, &[0x2300A]),
    (194763, &[0x65E3]),
    (194764, &[0x66F8]),
    (194765, &[0x6649]),
    (194766, &[0x3B19]),
    (194767, &[0x6691]),
    (194768, &[0x3B08]),
    (194769, &[0x3AE4]),
    (194770, &[0x5192]),
    (194771, &[0x5195]),
    (194772, &[0x6700]),
    (194773, &[0x669C]),
    (194774, &[0x80AD]),
    (194775, &[0x43D9]),
    (194776, &[0x6717]),
    (194777, &[0x671B]),
    (194778, &[0x6721]),
    (194779, &[0x675E]),
    (194780, &[0x6753]),
    (194781, &[0x233C3]),
    (194782, &[0x3B49]),
    (194783, &[0x67FA]),
    (194784, &[0x6785]),
    (194785, &[0x6852]),
    (194786, &[0x6885]),
    (194787, &[0x2346D]),
    (194788, &[0x688E]),
    (194789, &[0x681F]),
    (194790, &[0x6914]),
    (194791, &[0x3B9D]),
    (194792, &[0x6942]),
    (194793, &[0x69A3]),
    (194794, &[0x69EA]),
    (194795, &[0x6AA8]),
    (194796, &[0x236A3]),
    (194797, &[0x6ADB]),
    (194798, &[0x3C18]),
    (194799, &[0x6B21]),
    (194800, &[0x238A7]),
    (194801, &[0x6B54]),
    (194802, &[0x3C4E]),
    (194803, &[0x6B72]),
    (194804, &[0x6B9F]),
    (194805, &[0x6BBA]),
    (194806, &[0x6BBB]),
    (194807, &[0x23A8D]),
    (194808, &[0x21D0B]),
    (194809, &[0x23AFA]),
    (194810, &[0x6C4E]),
    (194811, &[0x23CBC]),
    (194812, &[0x6CBF]),
    (194813, &[0x6CCD]),
    (194814, &[0x6C67]),
    (194815, &[0x6D16]),
    (194816, &[0x6D3E]),
    (194817, &[0x6D77]),
    (194818, &[0x6D41]),
    (194819, &[0x6D69]),
    (194820, &[0x6D78]),
    (194821, &[0x6D85]),
    (194822, &[0x23D1E]),
    (194823, &[0x6D34]),
    (194824, &[0x6E2F]),
    (194825, &[0x6E6E]),
    (194826, &[0x3D33]),
    (194827, &[0x6ECB]),
    (194828, &[0x6EC7]),
    (194829, &[0x23ED1]),
    (194830, &[0x6DF9]),
    (194831, &[0x6F6E]),
    (194832, &[0x23F5E]),
    (194833, &[0x23F8E]),
    (194834, &[0x6FC6]),
    (194835, &[0x7039]),
    (194836, &[0x701E]),
    (194837, &[0x701B]),
    (194838, &[0x3D96]),
    (194839, &[0x704A]),
    (194840, &[0x707D]),
    (194841, &[0x7077]),
    (194842, &[0x70AD]),
    (194843, &[0x20525]),
    (194844, &[0x7145]),
    (194845, &[0x24263]),
    (194846, &[0x719C]),
    (194847, &[0x243AB]),
    (194848, &[0x7228]),
    (194849, &[0x7235]),
    (194850, &[0x7250]),
    (194851, &[0x24608]),
    (194852, &[0x7280]),
    (194853, &[0x7295]),
    (194854, &[0x24735]),
    (194855, &[0x24814]),
    (194856, &[0x737A]),
    (194857, &[0x738B]),
    (194858, &[0x3EAC]),
    (194859, &[0x73A5]),
    (194860, &[0x3EB8]),
    (194861, &[0x3EB8]),
    (194862, &[0x7447]),
    (194863, &[0x745C]),
    (194864, &[0x7471]),
    (194865, &[0x7485]),
    (194866, &[0x74CA]),
    (194867, &[0x3F1B]),
    (194868, &[0x7524]),
    (194869, &[0x24C36]),
    (194870, &[0x753E]),
    (194871, &[0x24C92]),
    (194872, &[0x7570]),
    (194873, &[0x2219F]),
    (194874, &[0x7610]),
    (194875, &[0x24FA1]),
    (194876, &[0x24FB8]),
    (194877, &[0x25044]),
    (194878, &[0x3FFC]),
    (194879, &[0x4008]),
    (194880, &[0x76F4]),
    (194881, &[0x250F3]),
    (194882, &[0x250F2]),
    (194883, &[0x25119]),
    (194884, &[0x25133]),
    (194885, &[0x771E]),
    (194886, &[0x771F]),
    (194887, &[0x771F]),
    (194888, &[0x774A]),
    (194889, &[0x4039]),
    (194890, &[0x778B]),
    (194891, &[0x4046]),
    (194892, &[0x4096]),
    (194893, &[0x2541D]),
    (194894, &[0x784E]),
    (194895, &[0x788C]),
    (194896, &[0x78CC]),
    (194897, &[0x40E3]),
    (194898, &[0x25626]),
    (194899, &[0x7956]),
    (194900, &[0x2569A]),
    (194901, &[0x256C5]),
    (194902, &[0x798F]),
    (194903, &[0x79EB]),
    (194904, &[0x412F]),
    (194905, &[0x7A40]),
    (194906, &[0x7A4A]),
    (194907, &[0x7A4F]),
    (194908, &[0x2597C]),
    (194909, &[0x25AA7]),
    (194910, &[0x25AA7]),
    (194911, &[0x7AEE]),
    (194912, &[0x4202]),
    (194913, &[0x25BAB]),
    (194914, &[0x7BC6]),
    (194915, &[0x7BC9]),
    (194916, &[0x4227]),
    (194917, &[0x25C80]),
    (194918, &[0x7CD2]),
    (194919, &[0x42A0]),
    (194920, &[0x7CE8]),
    (194921, &[0x7CE3]),
    (194922, &[0x7D00]),
    (194923, &[0x25F86]),
    (194924, &[0x7D63]),
    (194925, &[0x4301]),
    (194926, &[0x7DC7]),
    (194927, &[0x7E02]),
    (194928, &[0x7E45]),
    (194929, &[0x4334]),
    (194930, &[0x26228]),
    (194931, &[0x26247]),
    (194932, &[0x4359]),
    (194933, &[0x262D9]),
    (194934, &[0x7F7A]),
    (194935, &[0x2633E]),
    (194936, &[0x7F95]),
    (194937, &[0x7FFA]),
    (194938, &[0x8005]),
    (194939, &[0x264DA]),
    (194940, &[0x26523]),
    (194941, &[0x8060]),
    (194942, &[0x265A8]),
    (194943, &[0x8070]),
    (194944, &[0x2335F]),
    (194945, &[0x43D5]),
    (194946, &[0x80B2]),
    (194947, &[0x8103]),
    (194948, &[0x440B]),
    (194949, &[0x813E]),
    (194950, &[0x5AB5]),
    (194951, &[0x267A7]),
    (194952, &[0x267B5]),
    (194953, &[0x23393]),
    (194954, &[0x2339C]),
    (194955, &[0x8201]),
    (194956, &[0x8204]),
    (194957, &[0x8F9E]),
    (194958, &[0x446B]),
    (194959, &[0x8291]),
    (194960, &[0x828B]),
    (194961, &[0x829D]),
    (194962, &[0x52B3]),
    (194963, &[0x82B1]),
    (194964, &[0x82B3]),
    (194965, &[0x82BD]),
    (194966, &[0x82E6]),
    (194967, &[0x26B3C]),
    (194968, &[0x82E5]),
    (194969, &[0x831D]),
    (194970, &[0x8363]),
    (194971, &[0x83AD]),
    (194972, &[0x8323]),
    (194973, &[0x83BD]),
    (194974, &[0x83E7]),
    (194975, &[0x8457]),
    (194976, &[0x8353]),
    (194977, &[0x83CA]),
    (194978, &[0x83CC]),
    (194979, &[0x83DC]),
    (194980, &[0x26C36]),
    (194981, &[0x26D6B]),
    (194982, &[0x26CD5]),
    (194983, &[0x452B]),
    (194984, &[0x84F1]),
    (194985, &[0x84F3]),
    (194986, &[0x8516]),
    (194987, &[0x273CA]),
    (194988, &[0x8564]),
    (194989, &[0x26F2C]),
    (194990, &[0x455D]),
    (194991, &[0x4561]),
    (194992, &[0x26FB1]),
    (194993, &[0x270D2]),
    (194994, &[0x456B]),
    (194995, &[0x8650]),
    (194996, &[0x865C]),
    (194997, &[0x8667]),
    (194998, &[0x8669]),
    (194999, &[0x86A9]),
    (195000, &[0x8688]),
    (195001, &[0x870E]),
    (195002, &[0x86E2]),
    (195003, &[0x8779]),
    (195004, &[0x8728]),
    (195005, &[0x876B]),
    (195006, &[0x8786]),
    (195007, &[0x45D7]),
    (195008, &[0x87E1]),
    (195009, &[0x8801]),
    (195010, &[0x45F9]),
    (195011, &[0x8860]),
    (195012, &[0x8863]),
    (195013, &[0x27667]),
    (195014, &[0x88D7]),
    (195015, &[0x88DE]),
    (195016, &[0x4635]),
    (195017, &[0x88FA]),
    (195018, &[0x34BB]),
    (195019, &[0x278AE]),
    (195020, &[0x27966]),
    (195021, &[0x46BE]),
    (195022, &[0x46C7]),
    (195023, &[0x8AA0]),
    (195024, &[0x8AED]),
    (195025, &[0x8B8A]),
    (195026, &[0x8C55]),
    (195027, &[0x27CA8]),
    (195028, &[0x8CAB]),
    (195029, &[0x8CC1]),
    (195030, &[0x8D1B]),
    (195031, &[0x8D77]),
    (195032, &[0x27F2F]),
    (195033, &[0x20804]),
    (195034, &[0x8DCB]),
    (195035, &[0x8DBC]),
    (195036, &[0x8DF0]),
    (195037, &[0x208DE]),
    (195038, &[0x8ED4]),
    (195039, &[0x8F38]),
    (195040, &[0x285D2]),
    (195041, &[0x285ED]),
    (195042, &[0x9094]),
    (195043, &[0x90F1]),
    (195044, &[0x9111]),
    (195045, &[0x2872E]),
    (195046, &[0x911B]),
    (195047, &[0x9238]),
    (195048, &[0x92D7]),
    (195049, &[0x92D8]),
    (195050, &[0x927C]),
    (195051, &[0x93F9]),
    (195052, &[0x9415]),
    (195053, &[0x28BFA]),
    (195054, &[0x958B]),
    (195055, &[0x4995]),
    (195056, &[0x95B7]),
    (195057, &[0x28D77]),
    (195058, &[0x49E6]),
    (195059, &[0x96C3]),
    (195060, &[0x5DB2]),
    (195061, &[0x9723]),
    (195062, &[0x29145]),
    (195063, &[0x2921A]),
    (195064, &[0x4A6E]),
    (195065, &[0x4A76]),
    (195066, &[0x97E0]),
    (195067, &[0x2940A]),
    (195068, &[0x4AB2]),
    (195069, &[0x29496]),
    (195070, &[0x980B]),
    (195071, &[0x980B]),
    (195072, &[0x9829]),
    (195073, &[0x295B6]),
    (195074, &[0x98E2]),
    (195075, &[0x4B33]),
    (195076, &[0x9929]),
    (195077, &[0x99A7]),
    (195078, &[0x99C2]),
    (195079, &[0x99FE]),
    (195080, &[0x4BCE]),
    (195081, &[0x29B30]),
    (195082, &[0x9B12]),
    (195083, &[0x9C40]),
    (195084, &[0x9CFD]),
    (195085, &[0x4CCE]),
    (195086, &[0x4CED]),
    (195087, &[0x9D67]),
    (195088, &[0x2A0CE]),
    (195089, &[0x4CF8]),
    (195090, &[0x2A105]),
    (195091, &[0x2A20E]),
    (195092, &[0x2A291]),
    (195093, &[0x9EBB]),
    (195094, &[0x4D56]),
    (195095, &[0x9EF9]),
    (195096, &[0x9EFE]),
    (195097, &[0x9F05]),
    (195098, &[0x9F0F]),
    (195099, &[0x9F16]),
    (195100, &[0x9F3B]),
    (195101, &[0x2A600]),
];
static NFC_COMPOSE: &[(u32, u32, u32)] = &[
    (0x003C, 0x0338, 0x226E),
    (0x003D, 0x0338, 0x2260),
    (0x003E, 0x0338, 0x226F),
    (0x0041, 0x0300, 0x00C0),
    (0x0041, 0x0301, 0x00C1),
    (0x0041, 0x0302, 0x00C2),
    (0x0041, 0x0303, 0x00C3),
    (0x0041, 0x0304, 0x0100),
    (0x0041, 0x0306, 0x0102),
    (0x0041, 0x0307, 0x0226),
    (0x0041, 0x0308, 0x00C4),
    (0x0041, 0x0309, 0x1EA2),
    (0x0041, 0x030A, 0x00C5),
    (0x0041, 0x030C, 0x01CD),
    (0x0041, 0x030F, 0x0200),
    (0x0041, 0x0311, 0x0202),
    (0x0041, 0x0323, 0x1EA0),
    (0x0041, 0x0325, 0x1E00),
    (0x0041, 0x0328, 0x0104),
    (0x0042, 0x0307, 0x1E02),
    (0x0042, 0x0323, 0x1E04),
    (0x0042, 0x0331, 0x1E06),
    (0x0043, 0x0301, 0x0106),
    (0x0043, 0x0302, 0x0108),
    (0x0043, 0x0307, 0x010A),
    (0x0043, 0x030C, 0x010C),
    (0x0043, 0x0327, 0x00C7),
    (0x0044, 0x0307, 0x1E0A),
    (0x0044, 0x030C, 0x010E),
    (0x0044, 0x0323, 0x1E0C),
    (0x0044, 0x0327, 0x1E10),
    (0x0044, 0x032D, 0x1E12),
    (0x0044, 0x0331, 0x1E0E),
    (0x0045, 0x0300, 0x00C8),
    (0x0045, 0x0301, 0x00C9),
    (0x0045, 0x0302, 0x00CA),
    (0x0045, 0x0303, 0x1EBC),
    (0x0045, 0x0304, 0x0112),
    (0x0045, 0x0306, 0x0114),
    (0x0045, 0x0307, 0x0116),
    (0x0045, 0x0308, 0x00CB),
    (0x0045, 0x0309, 0x1EBA),
    (0x0045, 0x030C, 0x011A),
    (0x0045, 0x030F, 0x0204),
    (0x0045, 0x0311, 0x0206),
    (0x0045, 0x0323, 0x1EB8),
    (0x0045, 0x0327, 0x0228),
    (0x0045, 0x0328, 0x0118),
    (0x0045, 0x032D, 0x1E18),
    (0x0045, 0x0330, 0x1E1A),
    (0x0046, 0x0307, 0x1E1E),
    (0x0047, 0x0301, 0x01F4),
    (0x0047, 0x0302, 0x011C),
    (0x0047, 0x0304, 0x1E20),
    (0x0047, 0x0306, 0x011E),
    (0x0047, 0x0307, 0x0120),
    (0x0047, 0x030C, 0x01E6),
    (0x0047, 0x0327, 0x0122),
    (0x0048, 0x0302, 0x0124),
    (0x0048, 0x0307, 0x1E22),
    (0x0048, 0x0308, 0x1E26),
    (0x0048, 0x030C, 0x021E),
    (0x0048, 0x0323, 0x1E24),
    (0x0048, 0x0327, 0x1E28),
    (0x0048, 0x032E, 0x1E2A),
    (0x0049, 0x0300, 0x00CC),
    (0x0049, 0x0301, 0x00CD),
    (0x0049, 0x0302, 0x00CE),
    (0x0049, 0x0303, 0x0128),
    (0x0049, 0x0304, 0x012A),
    (0x0049, 0x0306, 0x012C),
    (0x0049, 0x0307, 0x0130),
    (0x0049, 0x0308, 0x00CF),
    (0x0049, 0x0309, 0x1EC8),
    (0x0049, 0x030C, 0x01CF),
    (0x0049, 0x030F, 0x0208),
    (0x0049, 0x0311, 0x020A),
    (0x0049, 0x0323, 0x1ECA),
    (0x0049, 0x0328, 0x012E),
    (0x0049, 0x0330, 0x1E2C),
    (0x004A, 0x0302, 0x0134),
    (0x004B, 0x0301, 0x1E30),
    (0x004B, 0x030C, 0x01E8),
    (0x004B, 0x0323, 0x1E32),
    (0x004B, 0x0327, 0x0136),
    (0x004B, 0x0331, 0x1E34),
    (0x004C, 0x0301, 0x0139),
    (0x004C, 0x030C, 0x013D),
    (0x004C, 0x0323, 0x1E36),
    (0x004C, 0x0327, 0x013B),
    (0x004C, 0x032D, 0x1E3C),
    (0x004C, 0x0331, 0x1E3A),
    (0x004D, 0x0301, 0x1E3E),
    (0x004D, 0x0307, 0x1E40),
    (0x004D, 0x0323, 0x1E42),
    (0x004E, 0x0300, 0x01F8),
    (0x004E, 0x0301, 0x0143),
    (0x004E, 0x0303, 0x00D1),
    (0x004E, 0x0307, 0x1E44),
    (0x004E, 0x030C, 0x0147),
    (0x004E, 0x0323, 0x1E46),
    (0x004E, 0x0327, 0x0145),
    (0x004E, 0x032D, 0x1E4A),
    (0x004E, 0x0331, 0x1E48),
    (0x004F, 0x0300, 0x00D2),
    (0x004F, 0x0301, 0x00D3),
    (0x004F, 0x0302, 0x00D4),
    (0x004F, 0x0303, 0x00D5),
    (0x004F, 0x0304, 0x014C),
    (0x004F, 0x0306, 0x014E),
    (0x004F, 0x0307, 0x022E),
    (0x004F, 0x0308, 0x00D6),
    (0x004F, 0x0309, 0x1ECE),
    (0x004F, 0x030B, 0x0150),
    (0x004F, 0x030C, 0x01D1),
    (0x004F, 0x030F, 0x020C),
    (0x004F, 0x0311, 0x020E),
    (0x004F, 0x031B, 0x01A0),
    (0x004F, 0x0323, 0x1ECC),
    (0x004F, 0x0328, 0x01EA),
    (0x0050, 0x0301, 0x1E54),
    (0x0050, 0x0307, 0x1E56),
    (0x0052, 0x0301, 0x0154),
    (0x0052, 0x0307, 0x1E58),
    (0x0052, 0x030C, 0x0158),
    (0x0052, 0x030F, 0x0210),
    (0x0052, 0x0311, 0x0212),
    (0x0052, 0x0323, 0x1E5A),
    (0x0052, 0x0327, 0x0156),
    (0x0052, 0x0331, 0x1E5E),
    (0x0053, 0x0301, 0x015A),
    (0x0053, 0x0302, 0x015C),
    (0x0053, 0x0307, 0x1E60),
    (0x0053, 0x030C, 0x0160),
    (0x0053, 0x0323, 0x1E62),
    (0x0053, 0x0326, 0x0218),
    (0x0053, 0x0327, 0x015E),
    (0x0054, 0x0307, 0x1E6A),
    (0x0054, 0x030C, 0x0164),
    (0x0054, 0x0323, 0x1E6C),
    (0x0054, 0x0326, 0x021A),
    (0x0054, 0x0327, 0x0162),
    (0x0054, 0x032D, 0x1E70),
    (0x0054, 0x0331, 0x1E6E),
    (0x0055, 0x0300, 0x00D9),
    (0x0055, 0x0301, 0x00DA),
    (0x0055, 0x0302, 0x00DB),
    (0x0055, 0x0303, 0x0168),
    (0x0055, 0x0304, 0x016A),
    (0x0055, 0x0306, 0x016C),
    (0x0055, 0x0308, 0x00DC),
    (0x0055, 0x0309, 0x1EE6),
    (0x0055, 0x030A, 0x016E),
    (0x0055, 0x030B, 0x0170),
    (0x0055, 0x030C, 0x01D3),
    (0x0055, 0x030F, 0x0214),
    (0x0055, 0x0311, 0x0216),
    (0x0055, 0x031B, 0x01AF),
    (0x0055, 0x0323, 0x1EE4),
    (0x0055, 0x0324, 0x1E72),
    (0x0055, 0x0328, 0x0172),
    (0x0055, 0x032D, 0x1E76),
    (0x0055, 0x0330, 0x1E74),
    (0x0056, 0x0303, 0x1E7C),
    (0x0056, 0x0323, 0x1E7E),
    (0x0057, 0x0300, 0x1E80),
    (0x0057, 0x0301, 0x1E82),
    (0x0057, 0x0302, 0x0174),
    (0x0057, 0x0307, 0x1E86),
    (0x0057, 0x0308, 0x1E84),
    (0x0057, 0x0323, 0x1E88),
    (0x0058, 0x0307, 0x1E8A),
    (0x0058, 0x0308, 0x1E8C),
    (0x0059, 0x0300, 0x1EF2),
    (0x0059, 0x0301, 0x00DD),
    (0x0059, 0x0302, 0x0176),
    (0x0059, 0x0303, 0x1EF8),
    (0x0059, 0x0304, 0x0232),
    (0x0059, 0x0307, 0x1E8E),
    (0x0059, 0x0308, 0x0178),
    (0x0059, 0x0309, 0x1EF6),
    (0x0059, 0x0323, 0x1EF4),
    (0x005A, 0x0301, 0x0179),
    (0x005A, 0x0302, 0x1E90),
    (0x005A, 0x0307, 0x017B),
    (0x005A, 0x030C, 0x017D),
    (0x005A, 0x0323, 0x1E92),
    (0x005A, 0x0331, 0x1E94),
    (0x0061, 0x0300, 0x00E0),
    (0x0061, 0x0301, 0x00E1),
    (0x0061, 0x0302, 0x00E2),
    (0x0061, 0x0303, 0x00E3),
    (0x0061, 0x0304, 0x0101),
    (0x0061, 0x0306, 0x0103),
    (0x0061, 0x0307, 0x0227),
    (0x0061, 0x0308, 0x00E4),
    (0x0061, 0x0309, 0x1EA3),
    (0x0061, 0x030A, 0x00E5),
    (0x0061, 0x030C, 0x01CE),
    (0x0061, 0x030F, 0x0201),
    (0x0061, 0x0311, 0x0203),
    (0x0061, 0x0323, 0x1EA1),
    (0x0061, 0x0325, 0x1E01),
    (0x0061, 0x0328, 0x0105),
    (0x0062, 0x0307, 0x1E03),
    (0x0062, 0x0323, 0x1E05),
    (0x0062, 0x0331, 0x1E07),
    (0x0063, 0x0301, 0x0107),
    (0x0063, 0x0302, 0x0109),
    (0x0063, 0x0307, 0x010B),
    (0x0063, 0x030C, 0x010D),
    (0x0063, 0x0327, 0x00E7),
    (0x0064, 0x0307, 0x1E0B),
    (0x0064, 0x030C, 0x010F),
    (0x0064, 0x0323, 0x1E0D),
    (0x0064, 0x0327, 0x1E11),
    (0x0064, 0x032D, 0x1E13),
    (0x0064, 0x0331, 0x1E0F),
    (0x0065, 0x0300, 0x00E8),
    (0x0065, 0x0301, 0x00E9),
    (0x0065, 0x0302, 0x00EA),
    (0x0065, 0x0303, 0x1EBD),
    (0x0065, 0x0304, 0x0113),
    (0x0065, 0x0306, 0x0115),
    (0x0065, 0x0307, 0x0117),
    (0x0065, 0x0308, 0x00EB),
    (0x0065, 0x0309, 0x1EBB),
    (0x0065, 0x030C, 0x011B),
    (0x0065, 0x030F, 0x0205),
    (0x0065, 0x0311, 0x0207),
    (0x0065, 0x0323, 0x1EB9),
    (0x0065, 0x0327, 0x0229),
    (0x0065, 0x0328, 0x0119),
    (0x0065, 0x032D, 0x1E19),
    (0x0065, 0x0330, 0x1E1B),
    (0x0066, 0x0307, 0x1E1F),
    (0x0067, 0x0301, 0x01F5),
    (0x0067, 0x0302, 0x011D),
    (0x0067, 0x0304, 0x1E21),
    (0x0067, 0x0306, 0x011F),
    (0x0067, 0x0307, 0x0121),
    (0x0067, 0x030C, 0x01E7),
    (0x0067, 0x0327, 0x0123),
    (0x0068, 0x0302, 0x0125),
    (0x0068, 0x0307, 0x1E23),
    (0x0068, 0x0308, 0x1E27),
    (0x0068, 0x030C, 0x021F),
    (0x0068, 0x0323, 0x1E25),
    (0x0068, 0x0327, 0x1E29),
    (0x0068, 0x032E, 0x1E2B),
    (0x0068, 0x0331, 0x1E96),
    (0x0069, 0x0300, 0x00EC),
    (0x0069, 0x0301, 0x00ED),
    (0x0069, 0x0302, 0x00EE),
    (0x0069, 0x0303, 0x0129),
    (0x0069, 0x0304, 0x012B),
    (0x0069, 0x0306, 0x012D),
    (0x0069, 0x0308, 0x00EF),
    (0x0069, 0x0309, 0x1EC9),
    (0x0069, 0x030C, 0x01D0),
    (0x0069, 0x030F, 0x0209),
    (0x0069, 0x0311, 0x020B),
    (0x0069, 0x0323, 0x1ECB),
    (0x0069, 0x0328, 0x012F),
    (0x0069, 0x0330, 0x1E2D),
    (0x006A, 0x0302, 0x0135),
    (0x006A, 0x030C, 0x01F0),
    (0x006B, 0x0301, 0x1E31),
    (0x006B, 0x030C, 0x01E9),
    (0x006B, 0x0323, 0x1E33),
    (0x006B, 0x0327, 0x0137),
    (0x006B, 0x0331, 0x1E35),
    (0x006C, 0x0301, 0x013A),
    (0x006C, 0x030C, 0x013E),
    (0x006C, 0x0323, 0x1E37),
    (0x006C, 0x0327, 0x013C),
    (0x006C, 0x032D, 0x1E3D),
    (0x006C, 0x0331, 0x1E3B),
    (0x006D, 0x0301, 0x1E3F),
    (0x006D, 0x0307, 0x1E41),
    (0x006D, 0x0323, 0x1E43),
    (0x006E, 0x0300, 0x01F9),
    (0x006E, 0x0301, 0x0144),
    (0x006E, 0x0303, 0x00F1),
    (0x006E, 0x0307, 0x1E45),
    (0x006E, 0x030C, 0x0148),
    (0x006E, 0x0323, 0x1E47),
    (0x006E, 0x0327, 0x0146),
    (0x006E, 0x032D, 0x1E4B),
    (0x006E, 0x0331, 0x1E49),
    (0x006F, 0x0300, 0x00F2),
    (0x006F, 0x0301, 0x00F3),
    (0x006F, 0x0302, 0x00F4),
    (0x006F, 0x0303, 0x00F5),
    (0x006F, 0x0304, 0x014D),
    (0x006F, 0x0306, 0x014F),
    (0x006F, 0x0307, 0x022F),
    (0x006F, 0x0308, 0x00F6),
    (0x006F, 0x0309, 0x1ECF),
    (0x006F, 0x030B, 0x0151),
    (0x006F, 0x030C, 0x01D2),
    (0x006F, 0x030F, 0x020D),
    (0x006F, 0x0311, 0x020F),
    (0x006F, 0x031B, 0x01A1),
    (0x006F, 0x0323, 0x1ECD),
    (0x006F, 0x0328, 0x01EB),
    (0x0070, 0x0301, 0x1E55),
    (0x0070, 0x0307, 0x1E57),
    (0x0072, 0x0301, 0x0155),
    (0x0072, 0x0307, 0x1E59),
    (0x0072, 0x030C, 0x0159),
    (0x0072, 0x030F, 0x0211),
    (0x0072, 0x0311, 0x0213),
    (0x0072, 0x0323, 0x1E5B),
    (0x0072, 0x0327, 0x0157),
    (0x0072, 0x0331, 0x1E5F),
    (0x0073, 0x0301, 0x015B),
    (0x0073, 0x0302, 0x015D),
    (0x0073, 0x0307, 0x1E61),
    (0x0073, 0x030C, 0x0161),
    (0x0073, 0x0323, 0x1E63),
    (0x0073, 0x0326, 0x0219),
    (0x0073, 0x0327, 0x015F),
    (0x0074, 0x0307, 0x1E6B),
    (0x0074, 0x0308, 0x1E97),
    (0x0074, 0x030C, 0x0165),
    (0x0074, 0x0323, 0x1E6D),
    (0x0074, 0x0326, 0x021B),
    (0x0074, 0x0327, 0x0163),
    (0x0074, 0x032D, 0x1E71),
    (0x0074, 0x0331, 0x1E6F),
    (0x0075, 0x0300, 0x00F9),
    (0x0075, 0x0301, 0x00FA),
    (0x0075, 0x0302, 0x00FB),
    (0x0075, 0x0303, 0x0169),
    (0x0075, 0x0304, 0x016B),
    (0x0075, 0x0306, 0x016D),
    (0x0075, 0x0308, 0x00FC),
    (0x0075, 0x0309, 0x1EE7),
    (0x0075, 0x030A, 0x016F),
    (0x0075, 0x030B, 0x0171),
    (0x0075, 0x030C, 0x01D4),
    (0x0075, 0x030F, 0x0215),
    (0x0075, 0x0311, 0x0217),
    (0x0075, 0x031B, 0x01B0),
    (0x0075, 0x0323, 0x1EE5),
    (0x0075, 0x0324, 0x1E73),
    (0x0075, 0x0328, 0x0173),
    (0x0075, 0x032D, 0x1E77),
    (0x0075, 0x0330, 0x1E75),
    (0x0076, 0x0303, 0x1E7D),
    (0x0076, 0x0323, 0x1E7F),
    (0x0077, 0x0300, 0x1E81),
    (0x0077, 0x0301, 0x1E83),
    (0x0077, 0x0302, 0x0175),
    (0x0077, 0x0307, 0x1E87),
    (0x0077, 0x0308, 0x1E85),
    (0x0077, 0x030A, 0x1E98),
    (0x0077, 0x0323, 0x1E89),
    (0x0078, 0x0307, 0x1E8B),
    (0x0078, 0x0308, 0x1E8D),
    (0x0079, 0x0300, 0x1EF3),
    (0x0079, 0x0301, 0x00FD),
    (0x0079, 0x0302, 0x0177),
    (0x0079, 0x0303, 0x1EF9),
    (0x0079, 0x0304, 0x0233),
    (0x0079, 0x0307, 0x1E8F),
    (0x0079, 0x0308, 0x00FF),
    (0x0079, 0x0309, 0x1EF7),
    (0x0079, 0x030A, 0x1E99),
    (0x0079, 0x0323, 0x1EF5),
    (0x007A, 0x0301, 0x017A),
    (0x007A, 0x0302, 0x1E91),
    (0x007A, 0x0307, 0x017C),
    (0x007A, 0x030C, 0x017E),
    (0x007A, 0x0323, 0x1E93),
    (0x007A, 0x0331, 0x1E95),
    (0x00A8, 0x0300, 0x1FED),
    (0x00A8, 0x0301, 0x0385),
    (0x00A8, 0x0342, 0x1FC1),
    (0x00C2, 0x0300, 0x1EA6),
    (0x00C2, 0x0301, 0x1EA4),
    (0x00C2, 0x0303, 0x1EAA),
    (0x00C2, 0x0309, 0x1EA8),
    (0x00C4, 0x0304, 0x01DE),
    (0x00C5, 0x0301, 0x01FA),
    (0x00C6, 0x0301, 0x01FC),
    (0x00C6, 0x0304, 0x01E2),
    (0x00C7, 0x0301, 0x1E08),
    (0x00CA, 0x0300, 0x1EC0),
    (0x00CA, 0x0301, 0x1EBE),
    (0x00CA, 0x0303, 0x1EC4),
    (0x00CA, 0x0309, 0x1EC2),
    (0x00CF, 0x0301, 0x1E2E),
    (0x00D4, 0x0300, 0x1ED2),
    (0x00D4, 0x0301, 0x1ED0),
    (0x00D4, 0x0303, 0x1ED6),
    (0x00D4, 0x0309, 0x1ED4),
    (0x00D5, 0x0301, 0x1E4C),
    (0x00D5, 0x0304, 0x022C),
    (0x00D5, 0x0308, 0x1E4E),
    (0x00D6, 0x0304, 0x022A),
    (0x00D8, 0x0301, 0x01FE),
    (0x00DC, 0x0300, 0x01DB),
    (0x00DC, 0x0301, 0x01D7),
    (0x00DC, 0x0304, 0x01D5),
    (0x00DC, 0x030C, 0x01D9),
    (0x00E2, 0x0300, 0x1EA7),
    (0x00E2, 0x0301, 0x1EA5),
    (0x00E2, 0x0303, 0x1EAB),
    (0x00E2, 0x0309, 0x1EA9),
    (0x00E4, 0x0304, 0x01DF),
    (0x00E5, 0x0301, 0x01FB),
    (0x00E6, 0x0301, 0x01FD),
    (0x00E6, 0x0304, 0x01E3),
    (0x00E7, 0x0301, 0x1E09),
    (0x00EA, 0x0300, 0x1EC1),
    (0x00EA, 0x0301, 0x1EBF),
    (0x00EA, 0x0303, 0x1EC5),
    (0x00EA, 0x0309, 0x1EC3),
    (0x00EF, 0x0301, 0x1E2F),
    (0x00F4, 0x0300, 0x1ED3),
    (0x00F4, 0x0301, 0x1ED1),
    (0x00F4, 0x0303, 0x1ED7),
    (0x00F4, 0x0309, 0x1ED5),
    (0x00F5, 0x0301, 0x1E4D),
    (0x00F5, 0x0304, 0x022D),
    (0x00F5, 0x0308, 0x1E4F),
    (0x00F6, 0x0304, 0x022B),
    (0x00F8, 0x0301, 0x01FF),
    (0x00FC, 0x0300, 0x01DC),
    (0x00FC, 0x0301, 0x01D8),
    (0x00FC, 0x0304, 0x01D6),
    (0x00FC, 0x030C, 0x01DA),
    (0x0102, 0x0300, 0x1EB0),
    (0x0102, 0x0301, 0x1EAE),
    (0x0102, 0x0303, 0x1EB4),
    (0x0102, 0x0309, 0x1EB2),
    (0x0103, 0x0300, 0x1EB1),
    (0x0103, 0x0301, 0x1EAF),
    (0x0103, 0x0303, 0x1EB5),
    (0x0103, 0x0309, 0x1EB3),
    (0x0112, 0x0300, 0x1E14),
    (0x0112, 0x0301, 0x1E16),
    (0x0113, 0x0300, 0x1E15),
    (0x0113, 0x0301, 0x1E17),
    (0x014C, 0x0300, 0x1E50),
    (0x014C, 0x0301, 0x1E52),
    (0x014D, 0x0300, 0x1E51),
    (0x014D, 0x0301, 0x1E53),
    (0x015A, 0x0307, 0x1E64),
    (0x015B, 0x0307, 0x1E65),
    (0x0160, 0x0307, 0x1E66),
    (0x0161, 0x0307, 0x1E67),
    (0x0168, 0x0301, 0x1E78),
    (0x0169, 0x0301, 0x1E79),
    (0x016A, 0x0308, 0x1E7A),
    (0x016B, 0x0308, 0x1E7B),
    (0x017F, 0x0307, 0x1E9B),
    (0x01A0, 0x0300, 0x1EDC),
    (0x01A0, 0x0301, 0x1EDA),
    (0x01A0, 0x0303, 0x1EE0),
    (0x01A0, 0x0309, 0x1EDE),
    (0x01A0, 0x0323, 0x1EE2),
    (0x01A1, 0x0300, 0x1EDD),
    (0x01A1, 0x0301, 0x1EDB),
    (0x01A1, 0x0303, 0x1EE1),
    (0x01A1, 0x0309, 0x1EDF),
    (0x01A1, 0x0323, 0x1EE3),
    (0x01AF, 0x0300, 0x1EEA),
    (0x01AF, 0x0301, 0x1EE8),
    (0x01AF, 0x0303, 0x1EEE),
    (0x01AF, 0x0309, 0x1EEC),
    (0x01AF, 0x0323, 0x1EF0),
    (0x01B0, 0x0300, 0x1EEB),
    (0x01B0, 0x0301, 0x1EE9),
    (0x01B0, 0x0303, 0x1EEF),
    (0x01B0, 0x0309, 0x1EED),
    (0x01B0, 0x0323, 0x1EF1),
    (0x01B7, 0x030C, 0x01EE),
    (0x01EA, 0x0304, 0x01EC),
    (0x01EB, 0x0304, 0x01ED),
    (0x0226, 0x0304, 0x01E0),
    (0x0227, 0x0304, 0x01E1),
    (0x0228, 0x0306, 0x1E1C),
    (0x0229, 0x0306, 0x1E1D),
    (0x022E, 0x0304, 0x0230),
    (0x022F, 0x0304, 0x0231),
    (0x0292, 0x030C, 0x01EF),
    (0x0391, 0x0300, 0x1FBA),
    (0x0391, 0x0301, 0x0386),
    (0x0391, 0x0304, 0x1FB9),
    (0x0391, 0x0306, 0x1FB8),
    (0x0391, 0x0313, 0x1F08),
    (0x0391, 0x0314, 0x1F09),
    (0x0391, 0x0345, 0x1FBC),
    (0x0395, 0x0300, 0x1FC8),
    (0x0395, 0x0301, 0x0388),
    (0x0395, 0x0313, 0x1F18),
    (0x0395, 0x0314, 0x1F19),
    (0x0397, 0x0300, 0x1FCA),
    (0x0397, 0x0301, 0x0389),
    (0x0397, 0x0313, 0x1F28),
    (0x0397, 0x0314, 0x1F29),
    (0x0397, 0x0345, 0x1FCC),
    (0x0399, 0x0300, 0x1FDA),
    (0x0399, 0x0301, 0x038A),
    (0x0399, 0x0304, 0x1FD9),
    (0x0399, 0x0306, 0x1FD8),
    (0x0399, 0x0308, 0x03AA),
    (0x0399, 0x0313, 0x1F38),
    (0x0399, 0x0314, 0x1F39),
    (0x039F, 0x0300, 0x1FF8),
    (0x039F, 0x0301, 0x038C),
    (0x039F, 0x0313, 0x1F48),
    (0x039F, 0x0314, 0x1F49),
    (0x03A1, 0x0314, 0x1FEC),
    (0x03A5, 0x0300, 0x1FEA),
    (0x03A5, 0x0301, 0x038E),
    (0x03A5, 0x0304, 0x1FE9),
    (0x03A5, 0x0306, 0x1FE8),
    (0x03A5, 0x0308, 0x03AB),
    (0x03A5, 0x0314, 0x1F59),
    (0x03A9, 0x0300, 0x1FFA),
    (0x03A9, 0x0301, 0x038F),
    (0x03A9, 0x0313, 0x1F68),
    (0x03A9, 0x0314, 0x1F69),
    (0x03A9, 0x0345, 0x1FFC),
    (0x03AC, 0x0345, 0x1FB4),
    (0x03AE, 0x0345, 0x1FC4),
    (0x03B1, 0x0300, 0x1F70),
    (0x03B1, 0x0301, 0x03AC),
    (0x03B1, 0x0304, 0x1FB1),
    (0x03B1, 0x0306, 0x1FB0),
    (0x03B1, 0x0313, 0x1F00),
    (0x03B1, 0x0314, 0x1F01),
    (0x03B1, 0x0342, 0x1FB6),
    (0x03B1, 0x0345, 0x1FB3),
    (0x03B5, 0x0300, 0x1F72),
    (0x03B5, 0x0301, 0x03AD),
    (0x03B5, 0x0313, 0x1F10),
    (0x03B5, 0x0314, 0x1F11),
    (0x03B7, 0x0300, 0x1F74),
    (0x03B7, 0x0301, 0x03AE),
    (0x03B7, 0x0313, 0x1F20),
    (0x03B7, 0x0314, 0x1F21),
    (0x03B7, 0x0342, 0x1FC6),
    (0x03B7, 0x0345, 0x1FC3),
    (0x03B9, 0x0300, 0x1F76),
    (0x03B9, 0x0301, 0x03AF),
    (0x03B9, 0x0304, 0x1FD1),
    (0x03B9, 0x0306, 0x1FD0),
    (0x03B9, 0x0308, 0x03CA),
    (0x03B9, 0x0313, 0x1F30),
    (0x03B9, 0x0314, 0x1F31),
    (0x03B9, 0x0342, 0x1FD6),
    (0x03BF, 0x0300, 0x1F78),
    (0x03BF, 0x0301, 0x03CC),
    (0x03BF, 0x0313, 0x1F40),
    (0x03BF, 0x0314, 0x1F41),
    (0x03C1, 0x0313, 0x1FE4),
    (0x03C1, 0x0314, 0x1FE5),
    (0x03C5, 0x0300, 0x1F7A),
    (0x03C5, 0x0301, 0x03CD),
    (0x03C5, 0x0304, 0x1FE1),
    (0x03C5, 0x0306, 0x1FE0),
    (0x03C5, 0x0308, 0x03CB),
    (0x03C5, 0x0313, 0x1F50),
    (0x03C5, 0x0314, 0x1F51),
    (0x03C5, 0x0342, 0x1FE6),
    (0x03C9, 0x0300, 0x1F7C),
    (0x03C9, 0x0301, 0x03CE),
    (0x03C9, 0x0313, 0x1F60),
    (0x03C9, 0x0314, 0x1F61),
    (0x03C9, 0x0342, 0x1FF6),
    (0x03C9, 0x0345, 0x1FF3),
    (0x03CA, 0x0300, 0x1FD2),
    (0x03CA, 0x0301, 0x0390),
    (0x03CA, 0x0342, 0x1FD7),
    (0x03CB, 0x0300, 0x1FE2),
    (0x03CB, 0x0301, 0x03B0),
    (0x03CB, 0x0342, 0x1FE7),
    (0x03CE, 0x0345, 0x1FF4),
    (0x03D2, 0x0301, 0x03D3),
    (0x03D2, 0x0308, 0x03D4),
    (0x0406, 0x0308, 0x0407),
    (0x0410, 0x0306, 0x04D0),
    (0x0410, 0x0308, 0x04D2),
    (0x0413, 0x0301, 0x0403),
    (0x0415, 0x0300, 0x0400),
    (0x0415, 0x0306, 0x04D6),
    (0x0415, 0x0308, 0x0401),
    (0x0416, 0x0306, 0x04C1),
    (0x0416, 0x0308, 0x04DC),
    (0x0417, 0x0308, 0x04DE),
    (0x0418, 0x0300, 0x040D),
    (0x0418, 0x0304, 0x04E2),
    (0x0418, 0x0306, 0x0419),
    (0x0418, 0x0308, 0x04E4),
    (0x041A, 0x0301, 0x040C),
    (0x041E, 0x0308, 0x04E6),
    (0x0423, 0x0304, 0x04EE),
    (0x0423, 0x0306, 0x040E),
    (0x0423, 0x0308, 0x04F0),
    (0x0423, 0x030B, 0x04F2),
    (0x0427, 0x0308, 0x04F4),
    (0x042B, 0x0308, 0x04F8),
    (0x042D, 0x0308, 0x04EC),
    (0x0430, 0x0306, 0x04D1),
    (0x0430, 0x0308, 0x04D3),
    (0x0433, 0x0301, 0x0453),
    (0x0435, 0x0300, 0x0450),
    (0x0435, 0x0306, 0x04D7),
    (0x0435, 0x0308, 0x0451),
    (0x0436, 0x0306, 0x04C2),
    (0x0436, 0x0308, 0x04DD),
    (0x0437, 0x0308, 0x04DF),
    (0x0438, 0x0300, 0x045D),
    (0x0438, 0x0304, 0x04E3),
    (0x0438, 0x0306, 0x0439),
    (0x0438, 0x0308, 0x04E5),
    (0x043A, 0x0301, 0x045C),
    (0x043E, 0x0308, 0x04E7),
    (0x0443, 0x0304, 0x04EF),
    (0x0443, 0x0306, 0x045E),
    (0x0443, 0x0308, 0x04F1),
    (0x0443, 0x030B, 0x04F3),
    (0x0447, 0x0308, 0x04F5),
    (0x044B, 0x0308, 0x04F9),
    (0x044D, 0x0308, 0x04ED),
    (0x0456, 0x0308, 0x0457),
    (0x0474, 0x030F, 0x0476),
    (0x0475, 0x030F, 0x0477),
    (0x04D8, 0x0308, 0x04DA),
    (0x04D9, 0x0308, 0x04DB),
    (0x04E8, 0x0308, 0x04EA),
    (0x04E9, 0x0308, 0x04EB),
    (0x0627, 0x0653, 0x0622),
    (0x0627, 0x0654, 0x0623),
    (0x0627, 0x0655, 0x0625),
    (0x0648, 0x0654, 0x0624),
    (0x064A, 0x0654, 0x0626),
    (0x06C1, 0x0654, 0x06C2),
    (0x06D2, 0x0654, 0x06D3),
    (0x06D5, 0x0654, 0x06C0),
    (0x0928, 0x093C, 0x0929),
    (0x0930, 0x093C, 0x0931),
    (0x0933, 0x093C, 0x0934),
    (0x09C7, 0x09BE, 0x09CB),
    (0x09C7, 0x09D7, 0x09CC),
    (0x0B47, 0x0B3E, 0x0B4B),
    (0x0B47, 0x0B56, 0x0B48),
    (0x0B47, 0x0B57, 0x0B4C),
    (0x0B92, 0x0BD7, 0x0B94),
    (0x0BC6, 0x0BBE, 0x0BCA),
    (0x0BC6, 0x0BD7, 0x0BCC),
    (0x0BC7, 0x0BBE, 0x0BCB),
    (0x0C46, 0x0C56, 0x0C48),
    (0x0CBF, 0x0CD5, 0x0CC0),
    (0x0CC6, 0x0CC2, 0x0CCA),
    (0x0CC6, 0x0CD5, 0x0CC7),
    (0x0CC6, 0x0CD6, 0x0CC8),
    (0x0CCA, 0x0CD5, 0x0CCB),
    (0x0D46, 0x0D3E, 0x0D4A),
    (0x0D46, 0x0D57, 0x0D4C),
    (0x0D47, 0x0D3E, 0x0D4B),
    (0x0DD9, 0x0DCA, 0x0DDA),
    (0x0DD9, 0x0DCF, 0x0DDC),
    (0x0DD9, 0x0DDF, 0x0DDE),
    (0x0DDC, 0x0DCA, 0x0DDD),
    (0x1025, 0x102E, 0x1026),
    (0x1B05, 0x1B35, 0x1B06),
    (0x1B07, 0x1B35, 0x1B08),
    (0x1B09, 0x1B35, 0x1B0A),
    (0x1B0B, 0x1B35, 0x1B0C),
    (0x1B0D, 0x1B35, 0x1B0E),
    (0x1B11, 0x1B35, 0x1B12),
    (0x1B3A, 0x1B35, 0x1B3B),
    (0x1B3C, 0x1B35, 0x1B3D),
    (0x1B3E, 0x1B35, 0x1B40),
    (0x1B3F, 0x1B35, 0x1B41),
    (0x1B42, 0x1B35, 0x1B43),
    (0x1E36, 0x0304, 0x1E38),
    (0x1E37, 0x0304, 0x1E39),
    (0x1E5A, 0x0304, 0x1E5C),
    (0x1E5B, 0x0304, 0x1E5D),
    (0x1E62, 0x0307, 0x1E68),
    (0x1E63, 0x0307, 0x1E69),
    (0x1EA0, 0x0302, 0x1EAC),
    (0x1EA0, 0x0306, 0x1EB6),
    (0x1EA1, 0x0302, 0x1EAD),
    (0x1EA1, 0x0306, 0x1EB7),
    (0x1EB8, 0x0302, 0x1EC6),
    (0x1EB9, 0x0302, 0x1EC7),
    (0x1ECC, 0x0302, 0x1ED8),
    (0x1ECD, 0x0302, 0x1ED9),
    (0x1F00, 0x0300, 0x1F02),
    (0x1F00, 0x0301, 0x1F04),
    (0x1F00, 0x0342, 0x1F06),
    (0x1F00, 0x0345, 0x1F80),
    (0x1F01, 0x0300, 0x1F03),
    (0x1F01, 0x0301, 0x1F05),
    (0x1F01, 0x0342, 0x1F07),
    (0x1F01, 0x0345, 0x1F81),
    (0x1F02, 0x0345, 0x1F82),
    (0x1F03, 0x0345, 0x1F83),
    (0x1F04, 0x0345, 0x1F84),
    (0x1F05, 0x0345, 0x1F85),
    (0x1F06, 0x0345, 0x1F86),
    (0x1F07, 0x0345, 0x1F87),
    (0x1F08, 0x0300, 0x1F0A),
    (0x1F08, 0x0301, 0x1F0C),
    (0x1F08, 0x0342, 0x1F0E),
    (0x1F08, 0x0345, 0x1F88),
    (0x1F09, 0x0300, 0x1F0B),
    (0x1F09, 0x0301, 0x1F0D),
    (0x1F09, 0x0342, 0x1F0F),
    (0x1F09, 0x0345, 0x1F89),
    (0x1F0A, 0x0345, 0x1F8A),
    (0x1F0B, 0x0345, 0x1F8B),
    (0x1F0C, 0x0345, 0x1F8C),
    (0x1F0D, 0x0345, 0x1F8D),
    (0x1F0E, 0x0345, 0x1F8E),
    (0x1F0F, 0x0345, 0x1F8F),
    (0x1F10, 0x0300, 0x1F12),
    (0x1F10, 0x0301, 0x1F14),
    (0x1F11, 0x0300, 0x1F13),
    (0x1F11, 0x0301, 0x1F15),
    (0x1F18, 0x0300, 0x1F1A),
    (0x1F18, 0x0301, 0x1F1C),
    (0x1F19, 0x0300, 0x1F1B),
    (0x1F19, 0x0301, 0x1F1D),
    (0x1F20, 0x0300, 0x1F22),
    (0x1F20, 0x0301, 0x1F24),
    (0x1F20, 0x0342, 0x1F26),
    (0x1F20, 0x0345, 0x1F90),
    (0x1F21, 0x0300, 0x1F23),
    (0x1F21, 0x0301, 0x1F25),
    (0x1F21, 0x0342, 0x1F27),
    (0x1F21, 0x0345, 0x1F91),
    (0x1F22, 0x0345, 0x1F92),
    (0x1F23, 0x0345, 0x1F93),
    (0x1F24, 0x0345, 0x1F94),
    (0x1F25, 0x0345, 0x1F95),
    (0x1F26, 0x0345, 0x1F96),
    (0x1F27, 0x0345, 0x1F97),
    (0x1F28, 0x0300, 0x1F2A),
    (0x1F28, 0x0301, 0x1F2C),
    (0x1F28, 0x0342, 0x1F2E),
    (0x1F28, 0x0345, 0x1F98),
    (0x1F29, 0x0300, 0x1F2B),
    (0x1F29, 0x0301, 0x1F2D),
    (0x1F29, 0x0342, 0x1F2F),
    (0x1F29, 0x0345, 0x1F99),
    (0x1F2A, 0x0345, 0x1F9A),
    (0x1F2B, 0x0345, 0x1F9B),
    (0x1F2C, 0x0345, 0x1F9C),
    (0x1F2D, 0x0345, 0x1F9D),
    (0x1F2E, 0x0345, 0x1F9E),
    (0x1F2F, 0x0345, 0x1F9F),
    (0x1F30, 0x0300, 0x1F32),
    (0x1F30, 0x0301, 0x1F34),
    (0x1F30, 0x0342, 0x1F36),
    (0x1F31, 0x0300, 0x1F33),
    (0x1F31, 0x0301, 0x1F35),
    (0x1F31, 0x0342, 0x1F37),
    (0x1F38, 0x0300, 0x1F3A),
    (0x1F38, 0x0301, 0x1F3C),
    (0x1F38, 0x0342, 0x1F3E),
    (0x1F39, 0x0300, 0x1F3B),
    (0x1F39, 0x0301, 0x1F3D),
    (0x1F39, 0x0342, 0x1F3F),
    (0x1F40, 0x0300, 0x1F42),
    (0x1F40, 0x0301, 0x1F44),
    (0x1F41, 0x0300, 0x1F43),
    (0x1F41, 0x0301, 0x1F45),
    (0x1F48, 0x0300, 0x1F4A),
    (0x1F48, 0x0301, 0x1F4C),
    (0x1F49, 0x0300, 0x1F4B),
    (0x1F49, 0x0301, 0x1F4D),
    (0x1F50, 0x0300, 0x1F52),
    (0x1F50, 0x0301, 0x1F54),
    (0x1F50, 0x0342, 0x1F56),
    (0x1F51, 0x0300, 0x1F53),
    (0x1F51, 0x0301, 0x1F55),
    (0x1F51, 0x0342, 0x1F57),
    (0x1F59, 0x0300, 0x1F5B),
    (0x1F59, 0x0301, 0x1F5D),
    (0x1F59, 0x0342, 0x1F5F),
    (0x1F60, 0x0300, 0x1F62),
    (0x1F60, 0x0301, 0x1F64),
    (0x1F60, 0x0342, 0x1F66),
    (0x1F60, 0x0345, 0x1FA0),
    (0x1F61, 0x0300, 0x1F63),
    (0x1F61, 0x0301, 0x1F65),
    (0x1F61, 0x0342, 0x1F67),
    (0x1F61, 0x0345, 0x1FA1),
    (0x1F62, 0x0345, 0x1FA2),
    (0x1F63, 0x0345, 0x1FA3),
    (0x1F64, 0x0345, 0x1FA4),
    (0x1F65, 0x0345, 0x1FA5),
    (0x1F66, 0x0345, 0x1FA6),
    (0x1F67, 0x0345, 0x1FA7),
    (0x1F68, 0x0300, 0x1F6A),
    (0x1F68, 0x0301, 0x1F6C),
    (0x1F68, 0x0342, 0x1F6E),
    (0x1F68, 0x0345, 0x1FA8),
    (0x1F69, 0x0300, 0x1F6B),
    (0x1F69, 0x0301, 0x1F6D),
    (0x1F69, 0x0342, 0x1F6F),
    (0x1F69, 0x0345, 0x1FA9),
    (0x1F6A, 0x0345, 0x1FAA),
    (0x1F6B, 0x0345, 0x1FAB),
    (0x1F6C, 0x0345, 0x1FAC),
    (0x1F6D, 0x0345, 0x1FAD),
    (0x1F6E, 0x0345, 0x1FAE),
    (0x1F6F, 0x0345, 0x1FAF),
    (0x1F70, 0x0345, 0x1FB2),
    (0x1F74, 0x0345, 0x1FC2),
    (0x1F7C, 0x0345, 0x1FF2),
    (0x1FB6, 0x0345, 0x1FB7),
    (0x1FBF, 0x0300, 0x1FCD),
    (0x1FBF, 0x0301, 0x1FCE),
    (0x1FBF, 0x0342, 0x1FCF),
    (0x1FC6, 0x0345, 0x1FC7),
    (0x1FF6, 0x0345, 0x1FF7),
    (0x1FFE, 0x0300, 0x1FDD),
    (0x1FFE, 0x0301, 0x1FDE),
    (0x1FFE, 0x0342, 0x1FDF),
    (0x2190, 0x0338, 0x219A),
    (0x2192, 0x0338, 0x219B),
    (0x2194, 0x0338, 0x21AE),
    (0x21D0, 0x0338, 0x21CD),
    (0x21D2, 0x0338, 0x21CF),
    (0x21D4, 0x0338, 0x21CE),
    (0x2203, 0x0338, 0x2204),
    (0x2208, 0x0338, 0x2209),
    (0x220B, 0x0338, 0x220C),
    (0x2223, 0x0338, 0x2224),
    (0x2225, 0x0338, 0x2226),
    (0x223C, 0x0338, 0x2241),
    (0x2243, 0x0338, 0x2244),
    (0x2245, 0x0338, 0x2247),
    (0x2248, 0x0338, 0x2249),
    (0x224D, 0x0338, 0x226D),
    (0x2261, 0x0338, 0x2262),
    (0x2264, 0x0338, 0x2270),
    (0x2265, 0x0338, 0x2271),
    (0x2272, 0x0338, 0x2274),
    (0x2273, 0x0338, 0x2275),
    (0x2276, 0x0338, 0x2278),
    (0x2277, 0x0338, 0x2279),
    (0x227A, 0x0338, 0x2280),
    (0x227B, 0x0338, 0x2281),
    (0x227C, 0x0338, 0x22E0),
    (0x227D, 0x0338, 0x22E1),
    (0x2282, 0x0338, 0x2284),
    (0x2283, 0x0338, 0x2285),
    (0x2286, 0x0338, 0x2288),
    (0x2287, 0x0338, 0x2289),
    (0x2291, 0x0338, 0x22E2),
    (0x2292, 0x0338, 0x22E3),
    (0x22A2, 0x0338, 0x22AC),
    (0x22A8, 0x0338, 0x22AD),
    (0x22A9, 0x0338, 0x22AE),
    (0x22AB, 0x0338, 0x22AF),
    (0x22B2, 0x0338, 0x22EA),
    (0x22B3, 0x0338, 0x22EB),
    (0x22B4, 0x0338, 0x22EC),
    (0x22B5, 0x0338, 0x22ED),
    (0x3046, 0x3099, 0x3094),
    (0x304B, 0x3099, 0x304C),
    (0x304D, 0x3099, 0x304E),
    (0x304F, 0x3099, 0x3050),
    (0x3051, 0x3099, 0x3052),
    (0x3053, 0x3099, 0x3054),
    (0x3055, 0x3099, 0x3056),
    (0x3057, 0x3099, 0x3058),
    (0x3059, 0x3099, 0x305A),
    (0x305B, 0x3099, 0x305C),
    (0x305D, 0x3099, 0x305E),
    (0x305F, 0x3099, 0x3060),
    (0x3061, 0x3099, 0x3062),
    (0x3064, 0x3099, 0x3065),
    (0x3066, 0x3099, 0x3067),
    (0x3068, 0x3099, 0x3069),
    (0x306F, 0x3099, 0x3070),
    (0x306F, 0x309A, 0x3071),
    (0x3072, 0x3099, 0x3073),
    (0x3072, 0x309A, 0x3074),
    (0x3075, 0x3099, 0x3076),
    (0x3075, 0x309A, 0x3077),
    (0x3078, 0x3099, 0x3079),
    (0x3078, 0x309A, 0x307A),
    (0x307B, 0x3099, 0x307C),
    (0x307B, 0x309A, 0x307D),
    (0x309D, 0x3099, 0x309E),
    (0x30A6, 0x3099, 0x30F4),
    (0x30AB, 0x3099, 0x30AC),
    (0x30AD, 0x3099, 0x30AE),
    (0x30AF, 0x3099, 0x30B0),
    (0x30B1, 0x3099, 0x30B2),
    (0x30B3, 0x3099, 0x30B4),
    (0x30B5, 0x3099, 0x30B6),
    (0x30B7, 0x3099, 0x30B8),
    (0x30B9, 0x3099, 0x30BA),
    (0x30BB, 0x3099, 0x30BC),
    (0x30BD, 0x3099, 0x30BE),
    (0x30BF, 0x3099, 0x30C0),
    (0x30C1, 0x3099, 0x30C2),
    (0x30C4, 0x3099, 0x30C5),
    (0x30C6, 0x3099, 0x30C7),
    (0x30C8, 0x3099, 0x30C9),
    (0x30CF, 0x3099, 0x30D0),
    (0x30CF, 0x309A, 0x30D1),
    (0x30D2, 0x3099, 0x30D3),
    (0x30D2, 0x309A, 0x30D4),
    (0x30D5, 0x3099, 0x30D6),
    (0x30D5, 0x309A, 0x30D7),
    (0x30D8, 0x3099, 0x30D9),
    (0x30D8, 0x309A, 0x30DA),
    (0x30DB, 0x3099, 0x30DC),
    (0x30DB, 0x309A, 0x30DD),
    (0x30EF, 0x3099, 0x30F7),
    (0x30F0, 0x3099, 0x30F8),
    (0x30F1, 0x3099, 0x30F9),
    (0x30F2, 0x3099, 0x30FA),
    (0x30FD, 0x3099, 0x30FE),
    (0x105D2, 0x0307, 0x105C9),
    (0x105DA, 0x0307, 0x105E4),
    (0x11099, 0x110BA, 0x1109A),
    (0x1109B, 0x110BA, 0x1109C),
    (0x110A5, 0x110BA, 0x110AB),
    (0x11131, 0x11127, 0x1112E),
    (0x11132, 0x11127, 0x1112F),
    (0x11347, 0x1133E, 0x1134B),
    (0x11347, 0x11357, 0x1134C),
    (0x11382, 0x113C9, 0x11383),
    (0x11384, 0x113BB, 0x11385),
    (0x1138B, 0x113C2, 0x1138E),
    (0x11390, 0x113C9, 0x11391),
    (0x113C2, 0x113B8, 0x113C7),
    (0x113C2, 0x113C2, 0x113C5),
    (0x113C2, 0x113C9, 0x113C8),
    (0x114B9, 0x114B0, 0x114BC),
    (0x114B9, 0x114BA, 0x114BB),
    (0x114B9, 0x114BD, 0x114BE),
    (0x115B8, 0x115AF, 0x115BA),
    (0x115B9, 0x115AF, 0x115BB),
    (0x11935, 0x11930, 0x11938),
    (0x1611E, 0x1611E, 0x16121),
    (0x1611E, 0x1611F, 0x16123),
    (0x1611E, 0x16120, 0x16125),
    (0x1611E, 0x16129, 0x16122),
    (0x16121, 0x1611F, 0x16126),
    (0x16121, 0x16120, 0x16128),
    (0x16122, 0x1611F, 0x16127),
    (0x16129, 0x1611F, 0x16124),
    (0x16D63, 0x16D67, 0x16D69),
    (0x16D67, 0x16D67, 0x16D68),
    (0x16D69, 0x16D67, 0x16D6A),
];
static NFC_CCC: &[(u32, u8)] = &[
    (0x0300, 230),
    (0x0301, 230),
    (0x0302, 230),
    (0x0303, 230),
    (0x0304, 230),
    (0x0305, 230),
    (0x0306, 230),
    (0x0307, 230),
    (0x0308, 230),
    (0x0309, 230),
    (0x030A, 230),
    (0x030B, 230),
    (0x030C, 230),
    (0x030D, 230),
    (0x030E, 230),
    (0x030F, 230),
    (0x0310, 230),
    (0x0311, 230),
    (0x0312, 230),
    (0x0313, 230),
    (0x0314, 230),
    (0x0315, 232),
    (0x0316, 220),
    (0x0317, 220),
    (0x0318, 220),
    (0x0319, 220),
    (0x031A, 232),
    (0x031B, 216),
    (0x031C, 220),
    (0x031D, 220),
    (0x031E, 220),
    (0x031F, 220),
    (0x0320, 220),
    (0x0321, 202),
    (0x0322, 202),
    (0x0323, 220),
    (0x0324, 220),
    (0x0325, 220),
    (0x0326, 220),
    (0x0327, 202),
    (0x0328, 202),
    (0x0329, 220),
    (0x032A, 220),
    (0x032B, 220),
    (0x032C, 220),
    (0x032D, 220),
    (0x032E, 220),
    (0x032F, 220),
    (0x0330, 220),
    (0x0331, 220),
    (0x0332, 220),
    (0x0333, 220),
    (0x0334, 1),
    (0x0335, 1),
    (0x0336, 1),
    (0x0337, 1),
    (0x0338, 1),
    (0x0339, 220),
    (0x033A, 220),
    (0x033B, 220),
    (0x033C, 220),
    (0x033D, 230),
    (0x033E, 230),
    (0x033F, 230),
    (0x0340, 230),
    (0x0341, 230),
    (0x0342, 230),
    (0x0343, 230),
    (0x0344, 230),
    (0x0345, 240),
    (0x0346, 230),
    (0x0347, 220),
    (0x0348, 220),
    (0x0349, 220),
    (0x034A, 230),
    (0x034B, 230),
    (0x034C, 230),
    (0x034D, 220),
    (0x034E, 220),
    (0x0350, 230),
    (0x0351, 230),
    (0x0352, 230),
    (0x0353, 220),
    (0x0354, 220),
    (0x0355, 220),
    (0x0356, 220),
    (0x0357, 230),
    (0x0358, 232),
    (0x0359, 220),
    (0x035A, 220),
    (0x035B, 230),
    (0x035C, 233),
    (0x035D, 234),
    (0x035E, 234),
    (0x035F, 233),
    (0x0360, 234),
    (0x0361, 234),
    (0x0362, 233),
    (0x0363, 230),
    (0x0364, 230),
    (0x0365, 230),
    (0x0366, 230),
    (0x0367, 230),
    (0x0368, 230),
    (0x0369, 230),
    (0x036A, 230),
    (0x036B, 230),
    (0x036C, 230),
    (0x036D, 230),
    (0x036E, 230),
    (0x036F, 230),
    (0x0483, 230),
    (0x0484, 230),
    (0x0485, 230),
    (0x0486, 230),
    (0x0487, 230),
    (0x0591, 220),
    (0x0592, 230),
    (0x0593, 230),
    (0x0594, 230),
    (0x0595, 230),
    (0x0596, 220),
    (0x0597, 230),
    (0x0598, 230),
    (0x0599, 230),
    (0x059A, 222),
    (0x059B, 220),
    (0x059C, 230),
    (0x059D, 230),
    (0x059E, 230),
    (0x059F, 230),
    (0x05A0, 230),
    (0x05A1, 230),
    (0x05A2, 220),
    (0x05A3, 220),
    (0x05A4, 220),
    (0x05A5, 220),
    (0x05A6, 220),
    (0x05A7, 220),
    (0x05A8, 230),
    (0x05A9, 230),
    (0x05AA, 220),
    (0x05AB, 230),
    (0x05AC, 230),
    (0x05AD, 222),
    (0x05AE, 228),
    (0x05AF, 230),
    (0x05B0, 10),
    (0x05B1, 11),
    (0x05B2, 12),
    (0x05B3, 13),
    (0x05B4, 14),
    (0x05B5, 15),
    (0x05B6, 16),
    (0x05B7, 17),
    (0x05B8, 18),
    (0x05B9, 19),
    (0x05BA, 19),
    (0x05BB, 20),
    (0x05BC, 21),
    (0x05BD, 22),
    (0x05BF, 23),
    (0x05C1, 24),
    (0x05C2, 25),
    (0x05C4, 230),
    (0x05C5, 220),
    (0x05C7, 18),
    (0x0610, 230),
    (0x0611, 230),
    (0x0612, 230),
    (0x0613, 230),
    (0x0614, 230),
    (0x0615, 230),
    (0x0616, 230),
    (0x0617, 230),
    (0x0618, 30),
    (0x0619, 31),
    (0x061A, 32),
    (0x064B, 27),
    (0x064C, 28),
    (0x064D, 29),
    (0x064E, 30),
    (0x064F, 31),
    (0x0650, 32),
    (0x0651, 33),
    (0x0652, 34),
    (0x0653, 230),
    (0x0654, 230),
    (0x0655, 220),
    (0x0656, 220),
    (0x0657, 230),
    (0x0658, 230),
    (0x0659, 230),
    (0x065A, 230),
    (0x065B, 230),
    (0x065C, 220),
    (0x065D, 230),
    (0x065E, 230),
    (0x065F, 220),
    (0x0670, 35),
    (0x06D6, 230),
    (0x06D7, 230),
    (0x06D8, 230),
    (0x06D9, 230),
    (0x06DA, 230),
    (0x06DB, 230),
    (0x06DC, 230),
    (0x06DF, 230),
    (0x06E0, 230),
    (0x06E1, 230),
    (0x06E2, 230),
    (0x06E3, 220),
    (0x06E4, 230),
    (0x06E7, 230),
    (0x06E8, 230),
    (0x06EA, 220),
    (0x06EB, 230),
    (0x06EC, 230),
    (0x06ED, 220),
    (0x0711, 36),
    (0x0730, 230),
    (0x0731, 220),
    (0x0732, 230),
    (0x0733, 230),
    (0x0734, 220),
    (0x0735, 230),
    (0x0736, 230),
    (0x0737, 220),
    (0x0738, 220),
    (0x0739, 220),
    (0x073A, 230),
    (0x073B, 220),
    (0x073C, 220),
    (0x073D, 230),
    (0x073E, 220),
    (0x073F, 230),
    (0x0740, 230),
    (0x0741, 230),
    (0x0742, 220),
    (0x0743, 230),
    (0x0744, 220),
    (0x0745, 230),
    (0x0746, 220),
    (0x0747, 230),
    (0x0748, 220),
    (0x0749, 230),
    (0x074A, 230),
    (0x07EB, 230),
    (0x07EC, 230),
    (0x07ED, 230),
    (0x07EE, 230),
    (0x07EF, 230),
    (0x07F0, 230),
    (0x07F1, 230),
    (0x07F2, 220),
    (0x07F3, 230),
    (0x07FD, 220),
    (0x0816, 230),
    (0x0817, 230),
    (0x0818, 230),
    (0x0819, 230),
    (0x081B, 230),
    (0x081C, 230),
    (0x081D, 230),
    (0x081E, 230),
    (0x081F, 230),
    (0x0820, 230),
    (0x0821, 230),
    (0x0822, 230),
    (0x0823, 230),
    (0x0825, 230),
    (0x0826, 230),
    (0x0827, 230),
    (0x0829, 230),
    (0x082A, 230),
    (0x082B, 230),
    (0x082C, 230),
    (0x082D, 230),
    (0x0859, 220),
    (0x085A, 220),
    (0x085B, 220),
    (0x0897, 230),
    (0x0898, 230),
    (0x0899, 220),
    (0x089A, 220),
    (0x089B, 220),
    (0x089C, 230),
    (0x089D, 230),
    (0x089E, 230),
    (0x089F, 230),
    (0x08CA, 230),
    (0x08CB, 230),
    (0x08CC, 230),
    (0x08CD, 230),
    (0x08CE, 230),
    (0x08CF, 220),
    (0x08D0, 220),
    (0x08D1, 220),
    (0x08D2, 220),
    (0x08D3, 220),
    (0x08D4, 230),
    (0x08D5, 230),
    (0x08D6, 230),
    (0x08D7, 230),
    (0x08D8, 230),
    (0x08D9, 230),
    (0x08DA, 230),
    (0x08DB, 230),
    (0x08DC, 230),
    (0x08DD, 230),
    (0x08DE, 230),
    (0x08DF, 230),
    (0x08E0, 230),
    (0x08E1, 230),
    (0x08E3, 220),
    (0x08E4, 230),
    (0x08E5, 230),
    (0x08E6, 220),
    (0x08E7, 230),
    (0x08E8, 230),
    (0x08E9, 220),
    (0x08EA, 230),
    (0x08EB, 230),
    (0x08EC, 230),
    (0x08ED, 220),
    (0x08EE, 220),
    (0x08EF, 220),
    (0x08F0, 27),
    (0x08F1, 28),
    (0x08F2, 29),
    (0x08F3, 230),
    (0x08F4, 230),
    (0x08F5, 230),
    (0x08F6, 220),
    (0x08F7, 230),
    (0x08F8, 230),
    (0x08F9, 220),
    (0x08FA, 220),
    (0x08FB, 230),
    (0x08FC, 230),
    (0x08FD, 230),
    (0x08FE, 230),
    (0x08FF, 230),
    (0x093C, 7),
    (0x094D, 9),
    (0x0951, 230),
    (0x0952, 220),
    (0x0953, 230),
    (0x0954, 230),
    (0x09BC, 7),
    (0x09CD, 9),
    (0x09FE, 230),
    (0x0A3C, 7),
    (0x0A4D, 9),
    (0x0ABC, 7),
    (0x0ACD, 9),
    (0x0B3C, 7),
    (0x0B4D, 9),
    (0x0BCD, 9),
    (0x0C3C, 7),
    (0x0C4D, 9),
    (0x0C55, 84),
    (0x0C56, 91),
    (0x0CBC, 7),
    (0x0CCD, 9),
    (0x0D3B, 9),
    (0x0D3C, 9),
    (0x0D4D, 9),
    (0x0DCA, 9),
    (0x0E38, 103),
    (0x0E39, 103),
    (0x0E3A, 9),
    (0x0E48, 107),
    (0x0E49, 107),
    (0x0E4A, 107),
    (0x0E4B, 107),
    (0x0EB8, 118),
    (0x0EB9, 118),
    (0x0EBA, 9),
    (0x0EC8, 122),
    (0x0EC9, 122),
    (0x0ECA, 122),
    (0x0ECB, 122),
    (0x0F18, 220),
    (0x0F19, 220),
    (0x0F35, 220),
    (0x0F37, 220),
    (0x0F39, 216),
    (0x0F71, 129),
    (0x0F72, 130),
    (0x0F74, 132),
    (0x0F7A, 130),
    (0x0F7B, 130),
    (0x0F7C, 130),
    (0x0F7D, 130),
    (0x0F80, 130),
    (0x0F82, 230),
    (0x0F83, 230),
    (0x0F84, 9),
    (0x0F86, 230),
    (0x0F87, 230),
    (0x0FC6, 220),
    (0x1037, 7),
    (0x1039, 9),
    (0x103A, 9),
    (0x108D, 220),
    (0x135D, 230),
    (0x135E, 230),
    (0x135F, 230),
    (0x1714, 9),
    (0x1715, 9),
    (0x1734, 9),
    (0x17D2, 9),
    (0x17DD, 230),
    (0x18A9, 228),
    (0x1939, 222),
    (0x193A, 230),
    (0x193B, 220),
    (0x1A17, 230),
    (0x1A18, 220),
    (0x1A60, 9),
    (0x1A75, 230),
    (0x1A76, 230),
    (0x1A77, 230),
    (0x1A78, 230),
    (0x1A79, 230),
    (0x1A7A, 230),
    (0x1A7B, 230),
    (0x1A7C, 230),
    (0x1A7F, 220),
    (0x1AB0, 230),
    (0x1AB1, 230),
    (0x1AB2, 230),
    (0x1AB3, 230),
    (0x1AB4, 230),
    (0x1AB5, 220),
    (0x1AB6, 220),
    (0x1AB7, 220),
    (0x1AB8, 220),
    (0x1AB9, 220),
    (0x1ABA, 220),
    (0x1ABB, 230),
    (0x1ABC, 230),
    (0x1ABD, 220),
    (0x1ABF, 220),
    (0x1AC0, 220),
    (0x1AC1, 230),
    (0x1AC2, 230),
    (0x1AC3, 220),
    (0x1AC4, 220),
    (0x1AC5, 230),
    (0x1AC6, 230),
    (0x1AC7, 230),
    (0x1AC8, 230),
    (0x1AC9, 230),
    (0x1ACA, 220),
    (0x1ACB, 230),
    (0x1ACC, 230),
    (0x1ACD, 230),
    (0x1ACE, 230),
    (0x1B34, 7),
    (0x1B44, 9),
    (0x1B6B, 230),
    (0x1B6C, 220),
    (0x1B6D, 230),
    (0x1B6E, 230),
    (0x1B6F, 230),
    (0x1B70, 230),
    (0x1B71, 230),
    (0x1B72, 230),
    (0x1B73, 230),
    (0x1BAA, 9),
    (0x1BAB, 9),
    (0x1BE6, 7),
    (0x1BF2, 9),
    (0x1BF3, 9),
    (0x1C37, 7),
    (0x1CD0, 230),
    (0x1CD1, 230),
    (0x1CD2, 230),
    (0x1CD4, 1),
    (0x1CD5, 220),
    (0x1CD6, 220),
    (0x1CD7, 220),
    (0x1CD8, 220),
    (0x1CD9, 220),
    (0x1CDA, 230),
    (0x1CDB, 230),
    (0x1CDC, 220),
    (0x1CDD, 220),
    (0x1CDE, 220),
    (0x1CDF, 220),
    (0x1CE0, 230),
    (0x1CE2, 1),
    (0x1CE3, 1),
    (0x1CE4, 1),
    (0x1CE5, 1),
    (0x1CE6, 1),
    (0x1CE7, 1),
    (0x1CE8, 1),
    (0x1CED, 220),
    (0x1CF4, 230),
    (0x1CF8, 230),
    (0x1CF9, 230),
    (0x1DC0, 230),
    (0x1DC1, 230),
    (0x1DC2, 220),
    (0x1DC3, 230),
    (0x1DC4, 230),
    (0x1DC5, 230),
    (0x1DC6, 230),
    (0x1DC7, 230),
    (0x1DC8, 230),
    (0x1DC9, 230),
    (0x1DCA, 220),
    (0x1DCB, 230),
    (0x1DCC, 230),
    (0x1DCD, 234),
    (0x1DCE, 214),
    (0x1DCF, 220),
    (0x1DD0, 202),
    (0x1DD1, 230),
    (0x1DD2, 230),
    (0x1DD3, 230),
    (0x1DD4, 230),
    (0x1DD5, 230),
    (0x1DD6, 230),
    (0x1DD7, 230),
    (0x1DD8, 230),
    (0x1DD9, 230),
    (0x1DDA, 230),
    (0x1DDB, 230),
    (0x1DDC, 230),
    (0x1DDD, 230),
    (0x1DDE, 230),
    (0x1DDF, 230),
    (0x1DE0, 230),
    (0x1DE1, 230),
    (0x1DE2, 230),
    (0x1DE3, 230),
    (0x1DE4, 230),
    (0x1DE5, 230),
    (0x1DE6, 230),
    (0x1DE7, 230),
    (0x1DE8, 230),
    (0x1DE9, 230),
    (0x1DEA, 230),
    (0x1DEB, 230),
    (0x1DEC, 230),
    (0x1DED, 230),
    (0x1DEE, 230),
    (0x1DEF, 230),
    (0x1DF0, 230),
    (0x1DF1, 230),
    (0x1DF2, 230),
    (0x1DF3, 230),
    (0x1DF4, 230),
    (0x1DF5, 230),
    (0x1DF6, 232),
    (0x1DF7, 228),
    (0x1DF8, 228),
    (0x1DF9, 220),
    (0x1DFA, 218),
    (0x1DFB, 230),
    (0x1DFC, 233),
    (0x1DFD, 220),
    (0x1DFE, 230),
    (0x1DFF, 220),
    (0x20D0, 230),
    (0x20D1, 230),
    (0x20D2, 1),
    (0x20D3, 1),
    (0x20D4, 230),
    (0x20D5, 230),
    (0x20D6, 230),
    (0x20D7, 230),
    (0x20D8, 1),
    (0x20D9, 1),
    (0x20DA, 1),
    (0x20DB, 230),
    (0x20DC, 230),
    (0x20E1, 230),
    (0x20E5, 1),
    (0x20E6, 1),
    (0x20E7, 230),
    (0x20E8, 220),
    (0x20E9, 230),
    (0x20EA, 1),
    (0x20EB, 1),
    (0x20EC, 220),
    (0x20ED, 220),
    (0x20EE, 220),
    (0x20EF, 220),
    (0x20F0, 230),
    (0x2CEF, 230),
    (0x2CF0, 230),
    (0x2CF1, 230),
    (0x2D7F, 9),
    (0x2DE0, 230),
    (0x2DE1, 230),
    (0x2DE2, 230),
    (0x2DE3, 230),
    (0x2DE4, 230),
    (0x2DE5, 230),
    (0x2DE6, 230),
    (0x2DE7, 230),
    (0x2DE8, 230),
    (0x2DE9, 230),
    (0x2DEA, 230),
    (0x2DEB, 230),
    (0x2DEC, 230),
    (0x2DED, 230),
    (0x2DEE, 230),
    (0x2DEF, 230),
    (0x2DF0, 230),
    (0x2DF1, 230),
    (0x2DF2, 230),
    (0x2DF3, 230),
    (0x2DF4, 230),
    (0x2DF5, 230),
    (0x2DF6, 230),
    (0x2DF7, 230),
    (0x2DF8, 230),
    (0x2DF9, 230),
    (0x2DFA, 230),
    (0x2DFB, 230),
    (0x2DFC, 230),
    (0x2DFD, 230),
    (0x2DFE, 230),
    (0x2DFF, 230),
    (0x302A, 218),
    (0x302B, 228),
    (0x302C, 232),
    (0x302D, 222),
    (0x302E, 224),
    (0x302F, 224),
    (0x3099, 8),
    (0x309A, 8),
    (0xA66F, 230),
    (0xA674, 230),
    (0xA675, 230),
    (0xA676, 230),
    (0xA677, 230),
    (0xA678, 230),
    (0xA679, 230),
    (0xA67A, 230),
    (0xA67B, 230),
    (0xA67C, 230),
    (0xA67D, 230),
    (0xA69E, 230),
    (0xA69F, 230),
    (0xA6F0, 230),
    (0xA6F1, 230),
    (0xA806, 9),
    (0xA82C, 9),
    (0xA8C4, 9),
    (0xA8E0, 230),
    (0xA8E1, 230),
    (0xA8E2, 230),
    (0xA8E3, 230),
    (0xA8E4, 230),
    (0xA8E5, 230),
    (0xA8E6, 230),
    (0xA8E7, 230),
    (0xA8E8, 230),
    (0xA8E9, 230),
    (0xA8EA, 230),
    (0xA8EB, 230),
    (0xA8EC, 230),
    (0xA8ED, 230),
    (0xA8EE, 230),
    (0xA8EF, 230),
    (0xA8F0, 230),
    (0xA8F1, 230),
    (0xA92B, 220),
    (0xA92C, 220),
    (0xA92D, 220),
    (0xA953, 9),
    (0xA9B3, 7),
    (0xA9C0, 9),
    (0xAAB0, 230),
    (0xAAB2, 230),
    (0xAAB3, 230),
    (0xAAB4, 220),
    (0xAAB7, 230),
    (0xAAB8, 230),
    (0xAABE, 230),
    (0xAABF, 230),
    (0xAAC1, 230),
    (0xAAF6, 9),
    (0xABED, 9),
    (0xFB1E, 26),
    (0xFE20, 230),
    (0xFE21, 230),
    (0xFE22, 230),
    (0xFE23, 230),
    (0xFE24, 230),
    (0xFE25, 230),
    (0xFE26, 230),
    (0xFE27, 220),
    (0xFE28, 220),
    (0xFE29, 220),
    (0xFE2A, 220),
    (0xFE2B, 220),
    (0xFE2C, 220),
    (0xFE2D, 220),
    (0xFE2E, 230),
    (0xFE2F, 230),
    (0x101FD, 220),
    (0x102E0, 220),
    (0x10376, 230),
    (0x10377, 230),
    (0x10378, 230),
    (0x10379, 230),
    (0x1037A, 230),
    (0x10A0D, 220),
    (0x10A0F, 230),
    (0x10A38, 230),
    (0x10A39, 1),
    (0x10A3A, 220),
    (0x10A3F, 9),
    (0x10AE5, 230),
    (0x10AE6, 220),
    (0x10D24, 230),
    (0x10D25, 230),
    (0x10D26, 230),
    (0x10D27, 230),
    (0x10D69, 230),
    (0x10D6A, 230),
    (0x10D6B, 230),
    (0x10D6C, 230),
    (0x10D6D, 230),
    (0x10EAB, 230),
    (0x10EAC, 230),
    (0x10EFD, 220),
    (0x10EFE, 220),
    (0x10EFF, 220),
    (0x10F46, 220),
    (0x10F47, 220),
    (0x10F48, 230),
    (0x10F49, 230),
    (0x10F4A, 230),
    (0x10F4B, 220),
    (0x10F4C, 230),
    (0x10F4D, 220),
    (0x10F4E, 220),
    (0x10F4F, 220),
    (0x10F50, 220),
    (0x10F82, 230),
    (0x10F83, 220),
    (0x10F84, 230),
    (0x10F85, 220),
    (0x11046, 9),
    (0x11070, 9),
    (0x1107F, 9),
    (0x110B9, 9),
    (0x110BA, 7),
    (0x11100, 230),
    (0x11101, 230),
    (0x11102, 230),
    (0x11133, 9),
    (0x11134, 9),
    (0x11173, 7),
    (0x111C0, 9),
    (0x111CA, 7),
    (0x11235, 9),
    (0x11236, 7),
    (0x112E9, 7),
    (0x112EA, 9),
    (0x1133B, 7),
    (0x1133C, 7),
    (0x1134D, 9),
    (0x11366, 230),
    (0x11367, 230),
    (0x11368, 230),
    (0x11369, 230),
    (0x1136A, 230),
    (0x1136B, 230),
    (0x1136C, 230),
    (0x11370, 230),
    (0x11371, 230),
    (0x11372, 230),
    (0x11373, 230),
    (0x11374, 230),
    (0x113CE, 9),
    (0x113CF, 9),
    (0x113D0, 9),
    (0x11442, 9),
    (0x11446, 7),
    (0x1145E, 230),
    (0x114C2, 9),
    (0x114C3, 7),
    (0x115BF, 9),
    (0x115C0, 7),
    (0x1163F, 9),
    (0x116B6, 9),
    (0x116B7, 7),
    (0x1172B, 9),
    (0x11839, 9),
    (0x1183A, 7),
    (0x1193D, 9),
    (0x1193E, 9),
    (0x11943, 7),
    (0x119E0, 9),
    (0x11A34, 9),
    (0x11A47, 9),
    (0x11A99, 9),
    (0x11C3F, 9),
    (0x11D42, 7),
    (0x11D44, 9),
    (0x11D45, 9),
    (0x11D97, 9),
    (0x11F41, 9),
    (0x11F42, 9),
    (0x1612F, 9),
    (0x16AF0, 1),
    (0x16AF1, 1),
    (0x16AF2, 1),
    (0x16AF3, 1),
    (0x16AF4, 1),
    (0x16B30, 230),
    (0x16B31, 230),
    (0x16B32, 230),
    (0x16B33, 230),
    (0x16B34, 230),
    (0x16B35, 230),
    (0x16B36, 230),
    (0x16FF0, 6),
    (0x16FF1, 6),
    (0x1BC9E, 1),
    (0x1D165, 216),
    (0x1D166, 216),
    (0x1D167, 1),
    (0x1D168, 1),
    (0x1D169, 1),
    (0x1D16D, 226),
    (0x1D16E, 216),
    (0x1D16F, 216),
    (0x1D170, 216),
    (0x1D171, 216),
    (0x1D172, 216),
    (0x1D17B, 220),
    (0x1D17C, 220),
    (0x1D17D, 220),
    (0x1D17E, 220),
    (0x1D17F, 220),
    (0x1D180, 220),
    (0x1D181, 220),
    (0x1D182, 220),
    (0x1D185, 230),
    (0x1D186, 230),
    (0x1D187, 230),
    (0x1D188, 230),
    (0x1D189, 230),
    (0x1D18A, 220),
    (0x1D18B, 220),
    (0x1D1AA, 230),
    (0x1D1AB, 230),
    (0x1D1AC, 230),
    (0x1D1AD, 230),
    (0x1D242, 230),
    (0x1D243, 230),
    (0x1D244, 230),
    (0x1E000, 230),
    (0x1E001, 230),
    (0x1E002, 230),
    (0x1E003, 230),
    (0x1E004, 230),
    (0x1E005, 230),
    (0x1E006, 230),
    (0x1E008, 230),
    (0x1E009, 230),
    (0x1E00A, 230),
    (0x1E00B, 230),
    (0x1E00C, 230),
    (0x1E00D, 230),
    (0x1E00E, 230),
    (0x1E00F, 230),
    (0x1E010, 230),
    (0x1E011, 230),
    (0x1E012, 230),
    (0x1E013, 230),
    (0x1E014, 230),
    (0x1E015, 230),
    (0x1E016, 230),
    (0x1E017, 230),
    (0x1E018, 230),
    (0x1E01B, 230),
    (0x1E01C, 230),
    (0x1E01D, 230),
    (0x1E01E, 230),
    (0x1E01F, 230),
    (0x1E020, 230),
    (0x1E021, 230),
    (0x1E023, 230),
    (0x1E024, 230),
    (0x1E026, 230),
    (0x1E027, 230),
    (0x1E028, 230),
    (0x1E029, 230),
    (0x1E02A, 230),
    (0x1E08F, 230),
    (0x1E130, 230),
    (0x1E131, 230),
    (0x1E132, 230),
    (0x1E133, 230),
    (0x1E134, 230),
    (0x1E135, 230),
    (0x1E136, 230),
    (0x1E2AE, 230),
    (0x1E2EC, 230),
    (0x1E2ED, 230),
    (0x1E2EE, 230),
    (0x1E2EF, 230),
    (0x1E4EC, 232),
    (0x1E4ED, 232),
    (0x1E4EE, 220),
    (0x1E4EF, 230),
    (0x1E5EE, 230),
    (0x1E5EF, 220),
    (0x1E8D0, 220),
    (0x1E8D1, 220),
    (0x1E8D2, 220),
    (0x1E8D3, 220),
    (0x1E8D4, 220),
    (0x1E8D5, 220),
    (0x1E8D6, 220),
    (0x1E944, 230),
    (0x1E945, 230),
    (0x1E946, 230),
    (0x1E947, 230),
    (0x1E948, 230),
    (0x1E949, 230),
    (0x1E94A, 7),
];

fn nfc_decomposition(cp: u32) -> Option<&'static [u32]> {
    NFC_DECOMP
        .binary_search_by_key(&cp, |&(key, _)| key)
        .ok()
        .map(|index| NFC_DECOMP[index].1)
}

fn nfc_combining_class(cp: u32) -> u8 {
    NFC_CCC
        .binary_search_by_key(&cp, |&(key, _)| key)
        .ok()
        .map(|index| NFC_CCC[index].1)
        .unwrap_or(0)
}

fn nfc_compose_pair(starter: u32, next: u32) -> Option<u32> {
    // Hangul syllables compose algorithmically (Unicode 3.12).
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const L_COUNT: u32 = 19;
    const V_COUNT: u32 = 21;
    const T_COUNT: u32 = 28;
    const N_COUNT: u32 = V_COUNT * T_COUNT;
    const S_COUNT: u32 = L_COUNT * N_COUNT;
    if (L_BASE..L_BASE + L_COUNT).contains(&starter) && (V_BASE..V_BASE + V_COUNT).contains(&next) {
        let l_index = starter - L_BASE;
        let v_index = next - V_BASE;
        return Some(S_BASE + (l_index * V_COUNT + v_index) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&starter)
        && (starter - S_BASE).is_multiple_of(T_COUNT)
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&next)
    {
        return Some(starter + (next - T_BASE));
    }
    NFC_COMPOSE
        .binary_search_by_key(&(starter, next), |&(left, right, _)| (left, right))
        .ok()
        .map(|index| NFC_COMPOSE[index].2)
}

fn nfc_decompose_char(ch: char, out: &mut Vec<char>) {
    let cp = ch as u32;
    // Hangul syllables decompose algorithmically.
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const V_COUNT: u32 = 21;
    const T_COUNT: u32 = 28;
    const N_COUNT: u32 = V_COUNT * T_COUNT;
    const S_COUNT: u32 = 19 * N_COUNT;
    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let s_index = cp - S_BASE;
        let l = L_BASE + s_index / N_COUNT;
        let v = V_BASE + (s_index % N_COUNT) / T_COUNT;
        let t = s_index % T_COUNT;
        out.push(char::from_u32(l).expect("Hangul lead is a scalar"));
        out.push(char::from_u32(v).expect("Hangul vowel is a scalar"));
        if t > 0 {
            out.push(char::from_u32(T_BASE + t).expect("Hangul tail is a scalar"));
        }
        return;
    }
    if let Some(parts) = nfc_decomposition(cp) {
        for part in parts {
            nfc_decompose_char(
                char::from_u32(*part).expect("decomposition part is a scalar"),
                out,
            );
        }
    } else {
        out.push(ch);
    }
}

/// Canonical NFC normalization, matching `unicodedata.normalize("NFC", text)`
/// for Unicode 16.0.0 data (the Python 3.14 reference). The data tables are
/// generated from `unicodedata`; Hangul composition/decomposition is
/// algorithmic.
pub fn nfc_normalize(text: &str) -> String {
    let mut chars = Vec::with_capacity(text.chars().count());
    for ch in text.chars() {
        nfc_decompose_char(ch, &mut chars);
    }
    // Canonical ordering: stable insertion sort of nonzero combining classes.
    let mut index = 1;
    while index < chars.len() {
        let ccc = nfc_combining_class(chars[index] as u32);
        if ccc != 0 {
            let mut j = index;
            while j > 0 {
                let previous = nfc_combining_class(chars[j - 1] as u32);
                if previous > ccc {
                    chars.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
        index += 1;
    }
    // Canonical composition.
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut starter: Option<usize> = None;
    let mut last_ccc = 0_u8;
    for ch in chars {
        let ccc = nfc_combining_class(ch as u32);
        if let Some(starter_index) = starter {
            let starter_char = out[starter_index];
            if last_ccc == 0 || last_ccc < ccc {
                if let Some(composed) = nfc_compose_pair(starter_char as u32, ch as u32) {
                    out[starter_index] =
                        char::from_u32(composed).expect("composed scalar is valid");
                    continue;
                }
            }
        }
        if ccc == 0 {
            starter = Some(out.len());
            last_ccc = 0;
        } else {
            last_ccc = ccc;
        }
        out.push(ch);
    }
    out.into_iter().collect()
}

/// Compile and run an ECMA-ish regular expression with the crate's `regex`
/// engine. Used by the template JSON-Schema validator for the `pattern`
/// keyword; `None` means the pattern uses features Rust's regex crate does not
/// support (look-around, backreferences).
pub fn regex_is_match(pattern: &str, text: &str) -> Option<bool> {
    Regex::new(pattern).ok().map(|regex| regex.is_match(text))
}

fn unicode_regex_matches(slot: &'static OnceLock<Regex>, pattern: &'static str, ch: char) -> bool {
    let regex = slot.get_or_init(|| Regex::new(pattern).expect("static Unicode class regex"));
    let mut buf = [0_u8; 4];
    regex.is_match(ch.encode_utf8(&mut buf))
}

fn is_letter(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic();
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    unicode_regex_matches(&RE, r"^\p{L}$", ch)
}

fn is_mark(ch: char) -> bool {
    if ch.is_ascii() {
        return false;
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    unicode_regex_matches(&RE, r"^\p{M}$", ch)
}

fn is_letter_or_mark(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_alphabetic();
    }
    if is_letter(ch) {
        return true;
    }
    is_mark(ch)
}

fn is_number(ch: char) -> bool {
    if ch.is_ascii() {
        return ch.is_ascii_digit();
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    unicode_regex_matches(&RE, r"^\p{N}$", ch)
}

fn is_whitespace(ch: char) -> bool {
    if ch.is_ascii() {
        return matches!(ch, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r');
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    unicode_regex_matches(&RE, r"^\s$", ch)
}

fn take_while<F: FnMut(char) -> bool>(text: &str, mut predicate: F) -> usize {
    let mut len = 0;
    for ch in text.chars() {
        if !predicate(ch) {
            break;
        }
        len += ch.len_utf8();
    }
    len
}

fn qwen_pretokenize(text: &str, include_marks: bool) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let rest = &text[pos..];
        let len = qwen_piece_len(rest, include_marks);
        pieces.push(&rest[..len]);
        pos += len;
    }
    pieces
}

fn qwen_piece_len(rest: &str, include_marks: bool) -> usize {
    let first = rest.chars().next().expect("non-empty remaining text");
    contraction_len(rest)
        .or_else(|| word_len(rest, include_marks))
        .or_else(|| is_number(first).then_some(first.len_utf8()))
        .or_else(|| punct_len(rest, include_marks))
        .or_else(|| newline_ws_len(rest))
        .or_else(|| ws_before_nonwhite_len(rest))
        .or_else(|| {
            let len = take_while(rest, is_whitespace);
            (len > 0).then_some(len)
        })
        .unwrap_or_else(|| first.len_utf8())
}

fn fallback_piece_len(rest: &str, matched: Option<usize>) -> usize {
    matched
        .or_else(|| newline_ws_len(rest))
        .or_else(|| ws_before_nonwhite_len(rest))
        .or_else(|| {
            let len = take_while(rest, is_whitespace);
            (len > 0).then_some(len)
        })
        .unwrap_or_else(|| rest.chars().next().map(char::len_utf8).unwrap_or(0))
}

fn regex_pretokenize<'a>(text: &'a str, regex: &'static Regex) -> Vec<&'a str> {
    let mut pieces = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let rest = &text[pos..];
        let matched = regex.find(rest).map(|m| m.end());
        let len = fallback_piece_len(rest, matched);
        pieces.push(&rest[..len]);
        pos += len;
    }
    pieces
}

fn o200k_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(?:[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*)",
        )
        .expect("static o200k pre-tokenizer regex")
    })
}

fn ling32_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(?:'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*)",
        )
        .expect("static ling32 pre-tokenizer regex")
    })
}

fn deepseek3_patterns() -> (&'static Regex, &'static Regex, &'static Regex) {
    static NUMBERS: OnceLock<Regex> = OnceLock::new();
    static CJK: OnceLock<Regex> = OnceLock::new();
    static TAIL: OnceLock<Regex> = OnceLock::new();
    let numbers = NUMBERS.get_or_init(|| Regex::new(r"\p{N}{1,3}").expect("number regex"));
    let cjk = CJK.get_or_init(|| Regex::new("[一-龥぀-ゟ゠-ヿ]+").expect("deepseek3 CJK regex"));
    let tail = TAIL.get_or_init(|| {
        Regex::new(
            r##"(?:[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*)"##,
        )
        .expect("deepseek3 tail regex")
    });
    (numbers, cjk, tail)
}

fn sequence_split<'a>(text: &'a str, regex: &Regex) -> Vec<&'a str> {
    let mut pieces = Vec::new();
    let mut pos = 0;
    for m in regex.find_iter(text) {
        if m.start() > pos {
            pieces.push(&text[pos..m.start()]);
        }
        pieces.push(&text[m.start()..m.end()]);
        pos = m.end();
    }
    if pos < text.len() {
        pieces.push(&text[pos..]);
    }
    pieces
}

fn deepseek3_pretokenize(text: &str) -> Vec<&str> {
    let (numbers, cjk, tail) = deepseek3_patterns();
    let mut pieces = vec![text];
    for regex in [numbers, cjk] {
        let mut next = Vec::new();
        for piece in pieces {
            next.extend(sequence_split(piece, regex));
        }
        pieces = next;
    }
    let mut out = Vec::new();
    for piece in pieces {
        out.extend(sequence_split(piece, tail));
    }
    out
}

/// The contraction arm, shared by the qwen35 and qwen2 patterns.
fn contraction_len(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.first() != Some(&b'\'') {
        return None;
    }
    match *bytes.get(1)? {
        b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D' => Some(2),
        b'r' | b'R' if matches!(bytes.get(2), Some(b'e' | b'E')) => Some(3),
        b'v' | b'V' if matches!(bytes.get(2), Some(b'e' | b'E')) => Some(3),
        b'l' | b'L' if matches!(bytes.get(2), Some(b'l' | b'L')) => Some(3),
        _ => None,
    }
}

/// `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` for qwen35, with `\p{M}` omitted for qwen2.
fn word_len(text: &str, include_marks: bool) -> Option<usize> {
    let letter = |ch: char| {
        if include_marks {
            is_letter_or_mark(ch)
        } else {
            is_letter(ch)
        }
    };
    let first = text.chars().next()?;
    if letter(first) {
        let len = take_while(text, letter);
        return (len > 0).then_some(len);
    }
    // The optional prefix may be punctuation, whitespace, or (for qwen2) a
    // combining mark, but not CR, LF, a letter or a number.
    if !matches!(first, '\r' | '\n') && !is_letter(first) && !is_number(first) {
        let offset = first.len_utf8();
        let second = text[offset..].chars().next()?;
        if letter(second) {
            return Some(offset + take_while(&text[offset..], letter));
        }
    }
    None
}

/// ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` for qwen35, without `\p{M}` exclusion
/// for qwen2.
fn punct_len(text: &str, include_marks: bool) -> Option<usize> {
    let is_punct = |ch: char| {
        if is_whitespace(ch) || is_number(ch) {
            return false;
        }
        if include_marks {
            !is_letter_or_mark(ch)
        } else {
            !is_letter(ch)
        }
    };
    let mut offset = 0;
    if let Some(after_space) = text.strip_prefix(' ') {
        if let Some(second) = after_space.chars().next() {
            if is_punct(second) {
                offset = 1;
            }
        }
    }
    if offset == 0 && !is_punct(text.chars().next()?) {
        return None;
    }
    let core = take_while(&text[offset..], is_punct);
    if core == 0 {
        return None;
    }
    let mut len = offset + core;
    len += take_while(&text[len..], |ch| matches!(ch, '\r' | '\n'));
    Some(len)
}

/// `\s*[\r\n]+`: a whitespace prefix ending at its last CR/LF. Trailing
/// non-newline whitespace is left for the following arm, as after regex
/// backtracking.
fn newline_ws_len(text: &str) -> Option<usize> {
    let run = take_while(text, is_whitespace);
    if run == 0 {
        return None;
    }
    text[..run]
        .char_indices()
        .filter(|(_, ch)| matches!(ch, '\r' | '\n'))
        .map(|(index, ch)| index + ch.len_utf8())
        .next_back()
}

/// `\s+(?!\S)`: at the end of text take the whole whitespace run; before a
/// non-whitespace character backtrack one character.
fn ws_before_nonwhite_len(text: &str) -> Option<usize> {
    let run = take_while(text, is_whitespace);
    if run == 0 {
        return None;
    }
    if run == text.len() {
        return Some(run);
    }
    let last_start = text[..run].char_indices().last()?.0;
    (last_start > 0).then_some(last_start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "bitinf-tokenizer-{}-{}-{}",
                process::id(),
                label,
                NEXT_DIR.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).expect("create temp fixture directory");
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn toy_parts() -> (Vec<String>, Vec<String>, Vec<i64>) {
        let table = bytes_to_unicode();
        let mut tokens: Vec<String> = table.iter().map(char::to_string).collect();
        let merges_text = [
            "t h", "th e", "i n", "a n", "an d", "Ġ t", "Ġt h", "Ġth e", "e r", "o n",
        ];
        let merges: Vec<String> = merges_text
            .iter()
            .map(|merge| {
                merge
                    .replace('Ġ', &byte_to_unicode(32).to_string())
                    .to_string()
            })
            .collect();
        for merge in &merges {
            let mut parts = merge.split(' ');
            let left = parts.next().unwrap();
            let right = parts.next().unwrap();
            tokens.push(format!("{left}{right}"));
        }
        tokens.extend(
            ["<|im_end|>", "<think>", "<|a|>", "<|a|>zz"]
                .iter()
                .map(|token| token.to_string()),
        );
        let mut types = vec![1_i64; tokens.len()];
        // Merged tokens are ordinary; the four appended literals are 3,4,3,3.
        types[tokens.len() - 4] = TOKEN_TYPE_CONTROL;
        types[tokens.len() - 3] = TOKEN_TYPE_USER_DEFINED;
        types[tokens.len() - 2] = TOKEN_TYPE_CONTROL;
        types[tokens.len() - 1] = TOKEN_TYPE_CONTROL;
        (tokens, merges, types)
    }

    fn write_fixture(
        label: &str,
        tokens: &[String],
        merges: &[String],
        types: &[i64],
        config: Option<&str>,
    ) -> TempDir {
        let dir = TempDir::new(label);
        let vocab: serde_json::Map<String, Value> = tokens
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), Value::from(id as u64)))
            .collect();
        fs::write(
            dir.path().join("vocab.json"),
            serde_json::to_vec(&Value::Object(vocab)).unwrap(),
        )
        .unwrap();
        fs::write(dir.path().join("merges.txt"), merges.join("\n")).unwrap();
        fs::write(
            dir.path().join("token_type.json"),
            serde_json::to_vec(types).unwrap(),
        )
        .unwrap();
        if let Some(config) = config {
            fs::write(dir.path().join("tokenizer.json"), config).unwrap();
        }
        dir
    }

    fn toy_tokenizer() -> Tokenizer {
        let (tokens, merges, types) = toy_parts();
        Tokenizer::new(tokens, merges, types, TokenizerOptions::default()).unwrap()
    }

    const GGUF_CHAT_TEMPLATE: &str = "{% for m in messages %}{{ m.content }}{% endfor %}";

    fn push_gguf_string(bytes: &mut Vec<u8>, text: &str) {
        bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
        bytes.extend_from_slice(text.as_bytes());
    }

    fn gguf_meta_string(key: &str, value: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        push_gguf_string(&mut bytes, key);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_string(&mut bytes, value);
        bytes
    }

    fn gguf_meta_u32(key: &str, value: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        push_gguf_string(&mut bytes, key);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
        bytes
    }

    fn gguf_meta_string_array(key: &str, values: &[String]) -> Vec<u8> {
        let mut bytes = Vec::new();
        push_gguf_string(&mut bytes, key);
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            push_gguf_string(&mut bytes, value);
        }
        bytes
    }

    fn gguf_meta_i32_array(key: &str, values: &[i64]) -> Vec<u8> {
        let mut bytes = Vec::new();
        push_gguf_string(&mut bytes, key);
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            bytes.extend_from_slice(&(*value as i32).to_le_bytes());
        }
        bytes
    }

    fn gguf_with(entries: Vec<Vec<u8>>) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for entry in entries {
            bytes.extend_from_slice(&entry);
        }
        bytes
    }

    fn gguf_tokenizer_fixture() -> Vec<u8> {
        let (tokens, merges, types) = toy_parts();
        gguf_with(vec![
            gguf_meta_string("tokenizer.ggml.model", "gpt2"),
            gguf_meta_string("tokenizer.ggml.pre", "qwen35"),
            gguf_meta_string_array("tokenizer.ggml.tokens", &tokens),
            gguf_meta_string_array("tokenizer.ggml.merges", &merges),
            gguf_meta_i32_array("tokenizer.ggml.token_type", &types),
            gguf_meta_u32("tokenizer.ggml.bos_token_id", 0),
            gguf_meta_u32("tokenizer.ggml.eos_token_id", 266),
            gguf_meta_string("tokenizer.chat_template", GGUF_CHAT_TEMPLATE),
        ])
    }

    fn hf_tokenizer_fixture() -> &'static str {
        r#"{
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "ab": 2},
                "merges": ["a b"],
                "ignore_merges": false
            },
            "added_tokens": [
                {"id": 3, "content": "<|im_end|>", "special": true},
                {"id": 4, "content": "<think>", "special": false}
            ]
        }"#
    }

    #[test]
    fn byte_unicode_alphabet_matches_gpt2_and_round_trips() {
        assert_eq!(byte_to_unicode(0), 'Ā');
        assert_eq!(byte_to_unicode(10), 'Ċ');
        assert_eq!(byte_to_unicode(32), 'Ġ');
        assert_eq!(byte_to_unicode(33), '!');
        assert_eq!(byte_to_unicode(126), '~');
        assert_eq!(byte_to_unicode(127), 'ġ');
        assert_eq!(byte_to_unicode(160), '\u{142}');
        assert_eq!(byte_to_unicode(161), '¡');
        assert_eq!(byte_to_unicode(172), '¬');
        assert_eq!(byte_to_unicode(173), 'Ń');
        assert_eq!(byte_to_unicode(174), '®');
        assert_eq!(byte_to_unicode(255), 'ÿ');

        let mut seen = std::collections::HashSet::new();
        for byte in 0..=255_u8 {
            let ch = byte_to_unicode(byte);
            assert!(seen.insert(ch), "byte {byte} reused {ch:?}");
            assert_eq!(unicode_to_byte(ch), Some(byte));
        }
        assert_eq!(seen.len(), 256);
        for ch in ['ń', '你', '🙂', '\u{144}', '\u{7f}'] {
            assert_eq!(unicode_to_byte(ch), None, "{ch:?} is not a byte symbol");
        }
    }

    #[test]
    fn directory_load_and_reference_vectors_match_bitinf_4f07a6b18() {
        let (tokens, merges, types) = toy_parts();
        let dir = write_fixture("vectors", &tokens, &merges, &types, None);
        // Deliberately add line endings a normal text editor/pack writer emits.
        fs::write(
            dir.path().join("merges.txt"),
            format!("{}\n", merges.join("\n")),
        )
        .unwrap();
        let tokenizer = Tokenizer::from_dir(dir.path()).unwrap();
        assert_eq!(tokenizer.vocab_size(), 270);
        assert_eq!(tokenizer.pre(), "qwen35");
        assert_eq!(tokenizer.token_types().len(), 270);
        assert_eq!(tokenizer.token_id("the"), Some(257));
        assert_eq!(tokenizer.special_token_id("<think>"), Some(267));
        assert_eq!(tokenizer.unknown_token_id(), None);

        // (text, encode(parse_special=false), encode(parse_special=true)).
        // Produced by /tmp/upstream_tokenizer_4f.py at baseline 4f07a6b18 with
        // these exact 270 tokens, ten merges, and four literal tokens.
        let vectors: &[(&str, &[u32], &[u32])] = &[
            ("", &[], &[]),
            ("the", &[257], &[257]),
            (" the", &[32, 257], &[32, 257]),
            // Guards rank-order BPE: `th e` (rank 1) beats `e r` (rank 8).
            ("there", &[257, 114, 101], &[257, 114, 101]),
            ("other", &[111, 257, 114], &[111, 257, 114]),
            ("in", &[258], &[258]),
            ("and", &[260], &[260]),
            (
                "tokenizer",
                &[116, 111, 107, 101, 110, 105, 122, 264],
                &[116, 111, 107, 101, 110, 105, 122, 264],
            ),
            (
                "Hello, world!",
                &[72, 101, 108, 108, 111, 44, 32, 119, 111, 114, 108, 100, 33],
                &[72, 101, 108, 108, 111, 44, 32, 119, 111, 114, 108, 100, 33],
            ),
            ("café", &[99, 97, 102, 195, 169], &[99, 97, 102, 195, 169]),
            (
                "你好",
                &[228, 189, 160, 229, 165, 189],
                &[228, 189, 160, 229, 165, 189],
            ),
            ("🙂", &[240, 159, 153, 130], &[240, 159, 153, 130]),
            ("a\r\nb", &[97, 13, 10, 98], &[97, 13, 10, 98]),
            ("  x", &[32, 32, 120], &[32, 32, 120]),
            ("x  ", &[120, 32, 32], &[120, 32, 32]),
            ("\n\n", &[10, 10], &[10, 10]),
            (
                "def f(x):\n\treturn x\n",
                &[
                    100, 101, 102, 32, 102, 40, 120, 41, 58, 10, 9, 114, 101, 116, 117, 114, 110,
                    32, 120, 10,
                ],
                &[
                    100, 101, 102, 32, 102, 40, 120, 41, 58, 10, 9, 114, 101, 116, 117, 114, 110,
                    32, 120, 10,
                ],
            ),
            ("don't", &[100, 265, 39, 116], &[100, 265, 39, 116]),
            // Type 4 is always one token; type 3 only with parse_special.
            ("<think>", &[267], &[267]),
            ("x<think>y", &[120, 267, 121], &[120, 267, 121]),
            (
                "<|im_end|>",
                &[60, 124, 105, 109, 95, 101, 110, 100, 124, 62],
                &[266],
            ),
            (
                "x<|im_end|>y",
                &[120, 60, 124, 105, 109, 95, 101, 110, 100, 124, 62, 121],
                &[120, 266, 121],
            ),
            ("<|a|>", &[60, 124, 97, 124, 62], &[268]),
            // Longest literal: `<|a|>zz` must not decompose as `<|a|>` + `zz`.
            ("<|a|>zz", &[60, 124, 97, 124, 62, 122, 122], &[269]),
            (
                "<|a|>zz<|a|>",
                &[60, 124, 97, 124, 62, 122, 122, 60, 124, 97, 124, 62],
                &[269, 268],
            ),
        ];
        for (text, ordinary, special) in vectors {
            let got_ordinary = tokenizer.encode(text, false).unwrap();
            let got_special = tokenizer.encode(text, true).unwrap();
            assert_eq!(&got_ordinary, ordinary, "ordinary {text:?}");
            assert_eq!(&got_special, special, "parse_special {text:?}");
            assert_eq!(tokenizer.decode(&got_ordinary).unwrap(), *text);
            assert_eq!(tokenizer.decode_strict(&got_special).unwrap(), *text);
        }
    }

    #[test]
    fn qwen35_pieces_match_the_reference_splitter() {
        let tokenizer = toy_tokenizer();
        let cases: &[(&str, &[&str])] = &[
            ("", &[]),
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            ("café", &["café"]),
            ("你好", &["你好"]),
            ("🙂", &["🙂"]),
            ("a\r\nb", &["a", "\r\n", "b"]),
            ("  x", &[" ", " x"]),
            ("x  ", &["x", "  "]),
            ("\n\n", &["\n\n"]),
            ("don't", &["don", "'t"]),
            (
                "def f(x):\n\treturn x\n",
                &["def", " f", "(x", "):\n", "\treturn", " x", "\n"],
            ),
            ("<|im_end|>", &["<|", "im", "_end", "|>"]),
        ];
        for (text, expected) in cases {
            assert_eq!(&tokenizer.pretokenize(text), expected, "{text:?}");
        }
    }

    #[test]
    fn qwen35_groups_combining_marks_while_qwen2_does_not() {
        let tokens: Vec<String> = ["a", "b", "ab", "a\u{301}", "\u{301}-"]
            .iter()
            .map(|token| token.to_string())
            .collect();
        let options = |pre: &str| TokenizerOptions {
            pre: pre.to_string(),
            ..TokenizerOptions::default()
        };
        let qwen35 = Tokenizer::new(tokens.clone(), vec![], vec![], options("qwen35")).unwrap();
        let qwen2 = Tokenizer::new(tokens, vec![], vec![], options("qwen2")).unwrap();
        assert_eq!(qwen35.pretokenize("a\u{301}-"), ["a\u{301}", "-"]);
        assert_eq!(qwen2.pretokenize("a\u{301}-"), ["a", "\u{301}-"]);
    }

    #[test]
    fn qwen4_uses_qwen35_split_and_whole_piece_vocab_lookup() {
        let tokens: Vec<String> = ["a", "b", "c", "ab", "abc", "a\u{301}", "\u{301}-"]
            .iter()
            .map(|token| token.to_string())
            .collect();
        let merges = vec!["a b".to_string()];
        let options = |pre: &str| TokenizerOptions {
            pre: pre.to_string(),
            ..TokenizerOptions::default()
        };
        let qwen4 =
            Tokenizer::new(tokens.clone(), merges.clone(), vec![], options("qwen4")).unwrap();
        let qwen35 = Tokenizer::new(tokens, merges, vec![], options("qwen35")).unwrap();
        assert!(qwen4.ignore_merges());
        assert!(!qwen35.ignore_merges());
        assert_eq!(qwen4.pretokenize("a\u{301}-"), ["a\u{301}", "-"]);
        assert_eq!(qwen4.encode("abc", false).unwrap(), [4]);
        assert_eq!(qwen35.encode("abc", false).unwrap(), [3, 2]);
    }

    #[test]
    fn unknown_symbols_fall_back_to_type_2_or_error() {
        let dir = write_fixture(
            "unknown",
            &["x".to_string(), "<unk>".to_string()],
            &[],
            &[1, TOKEN_TYPE_UNKNOWN],
            None,
        );
        let tokenizer = Tokenizer::from_dir(dir.path()).unwrap();
        assert_eq!(tokenizer.unknown_token_id(), Some(1));
        // `?` and each UTF-8 byte of `é` are final BPE symbols absent from the
        // tiny vocabulary; each is replaced by the explicit unknown id.
        assert_eq!(tokenizer.encode("x?", false).unwrap(), [0, 1]);
        assert_eq!(tokenizer.encode("é", false).unwrap(), [1, 1]);
        // Type 2 is not a control literal for decode, so its ordinary byte
        // alphabet spelling round-trips as literal text.
        assert_eq!(tokenizer.decode(&[1]).unwrap(), "<unk>");

        let dir = write_fixture("no-unknown", &["x".to_string()], &[], &[1], None);
        let tokenizer = Tokenizer::from_dir(dir.path()).unwrap();
        assert_eq!(
            tokenizer.encode("x?", false),
            Err(TokenizerError::UnknownToken {
                token: byte_to_unicode(b'?').to_string()
            })
        );

        let tokens = vec!["x".to_string()];
        let bad = TokenizerOptions {
            unknown_token_id: Some(9),
            ..TokenizerOptions::default()
        };
        assert_eq!(
            Tokenizer::new(tokens, vec![], vec![1], bad),
            Err(TokenizerError::InvalidUnknownToken {
                id: 9,
                vocab_size: 1
            })
        );
    }

    #[test]
    fn invalid_ids_and_non_alphabet_tokens_have_typed_errors() {
        let tokenizer = toy_tokenizer();
        assert_eq!(tokenizer.token_bytes(0).unwrap(), [0]);
        assert_eq!(tokenizer.token_bytes(255).unwrap(), [255]);
        assert_eq!(
            tokenizer.token_bytes(999),
            Err(TokenizerError::UnknownTokenId {
                id: 999,
                vocab_size: 270
            })
        );
        assert_eq!(
            tokenizer.decode(&[999]),
            Err(TokenizerError::UnknownTokenId {
                id: 999,
                vocab_size: 270
            })
        );

        // A token outside the alphabet is harmless only for CONTROL/USER_DEFINED.
        let options = TokenizerOptions {
            special_ids: BTreeMap::from([("bos".to_string(), 0)]),
            ..TokenizerOptions::default()
        };
        let tokens = vec!["你".to_string(), "｜User｜".to_string()];
        let types = vec![1, TOKEN_TYPE_CONTROL];
        let tokenizer = Tokenizer::new(tokens, vec![], types, options).unwrap();
        assert_eq!(
            tokenizer.token_bytes(0),
            Err(TokenizerError::TokenOutsideByteAlphabet { id: 0, ch: '你' })
        );
        assert_eq!(tokenizer.token_bytes(1).unwrap(), "｜User｜".as_bytes());
        assert!(matches!(
            tokenizer.encode("｜User｜", false),
            Err(TokenizerError::UnknownToken { .. })
        ));
        assert_eq!(
            tokenizer.encode("｜User｜", true).unwrap(),
            [1],
            "a CONTROL literal is one raw token only when parse_special is set"
        );
        assert_eq!(tokenizer.special_ids().get("bos"), Some(&0));
    }

    #[test]
    fn decode_uses_replacement_by_default_and_strict_variant_errors() {
        let tokens: Vec<String> = [byte_to_unicode(0xc3), byte_to_unicode(0x28)]
            .iter()
            .map(char::to_string)
            .collect();
        let tokenizer =
            Tokenizer::new(tokens, vec![], vec![1, 1], TokenizerOptions::default()).unwrap();
        assert_eq!(tokenizer.decode(&[0, 1]).unwrap(), "\u{fffd}(");
        assert!(matches!(
            tokenizer.decode_strict(&[0, 1]),
            Err(TokenizerError::InvalidUtf8 { .. })
        ));
    }

    #[test]
    fn constructor_validation_reports_typed_errors() {
        let token = |text: &str| vec![text.to_string()];
        assert_eq!(
            Tokenizer::new(
                vec!["a".to_string(), "a".to_string()],
                vec![],
                vec![],
                TokenizerOptions::default()
            ),
            Err(TokenizerError::DuplicateToken {
                token: "a".to_string()
            })
        );
        assert_eq!(
            Tokenizer::new(
                token("a"),
                vec!["a".to_string()],
                vec![],
                TokenizerOptions::default()
            ),
            Err(TokenizerError::MergeNotPair {
                index: 0,
                merge: "a".to_string()
            })
        );
        assert_eq!(
            Tokenizer::new(
                token("a"),
                vec!["a b".to_string()],
                vec![],
                TokenizerOptions::default()
            ),
            Err(TokenizerError::MergeTokenOutsideVocab {
                index: 0,
                merge: "a b".to_string(),
                token: "b".to_string()
            })
        );
        assert_eq!(
            Tokenizer::new(token("a"), vec![], vec![1, 1], TokenizerOptions::default()),
            Err(TokenizerError::TokenTypesLength {
                tokens: 1,
                types: 2
            })
        );
        assert_eq!(
            Tokenizer::new(
                token("a"),
                vec![],
                vec![],
                TokenizerOptions {
                    pre: "qwen3".to_string(),
                    ..TokenizerOptions::default()
                }
            ),
            Err(TokenizerError::UnknownPreTokenizer("qwen3".to_string()))
        );
        let deepseek = Tokenizer::new(
            token("a"),
            vec![],
            vec![],
            TokenizerOptions {
                pre: "deepseek3".to_string(),
                ..TokenizerOptions::default()
            },
        )
        .expect("deepseek3 is ported");
        assert_eq!(deepseek.pre(), "deepseek3");
        let nfc = Tokenizer::new(
            token("a"),
            vec![],
            vec![],
            TokenizerOptions {
                normalizer: Some("nfc".to_string()),
                ..TokenizerOptions::default()
            },
        )
        .expect("NFC is supported");
        assert!(nfc.normalizes_nfc());
        assert_eq!(nfc.normalizer(), Some("nfc"));
        assert_eq!(
            Tokenizer::new(
                token("a"),
                vec![],
                vec![],
                TokenizerOptions {
                    normalizer: Some("nfkc".to_string()),
                    ..TokenizerOptions::default()
                }
            ),
            Err(TokenizerError::InvalidNormalizer("nfkc".to_string()))
        );
    }

    #[test]
    fn directory_validation_errors_are_typed() {
        let dir = TempDir::new("gap");
        fs::write(dir.path().join("vocab.json"), r#"{"a":0,"b":2}"#).unwrap();
        fs::write(dir.path().join("merges.txt"), "").unwrap();
        fs::write(dir.path().join("token_type.json"), "[]").unwrap();
        assert_eq!(
            Tokenizer::from_dir(dir.path()),
            Err(TokenizerError::NonContiguousVocabIds {
                expected: 1,
                found: 2
            })
        );

        let dir = TempDir::new("bad-json");
        fs::write(dir.path().join("vocab.json"), "{").unwrap();
        fs::write(dir.path().join("merges.txt"), "").unwrap();
        fs::write(dir.path().join("token_type.json"), "[]").unwrap();
        assert!(matches!(
            Tokenizer::from_dir(dir.path()),
            Err(TokenizerError::InvalidJson { .. })
        ));

        let dir = TempDir::new("missing");
        assert!(matches!(
            Tokenizer::from_dir(dir.path()),
            Err(TokenizerError::Io { .. })
        ));
    }

    #[test]
    fn optional_config_controls_pre_specials_and_unknown_token() {
        let dir = write_fixture(
            "config",
            &[
                "a".to_string(),
                "b".to_string(),
                "ab".to_string(),
                "<unk>".to_string(),
            ],
            &["a b".to_string()],
            &[1, 1, 1, TOKEN_TYPE_UNKNOWN],
            Some(r#"{"pre":"qwen4","special_ids":{"eos":3},"unk_token":"<unk>"}"#),
        );
        let tokenizer = Tokenizer::from_dir(dir.path()).unwrap();
        assert_eq!(tokenizer.pre(), "qwen4");
        assert!(tokenizer.ignore_merges());
        assert_eq!(tokenizer.special_ids().get("eos"), Some(&3));
        assert_eq!(tokenizer.unknown_token_id(), Some(3));
        assert_eq!(tokenizer.encode("ab", false).unwrap(), [2]);

        // Malformed optional tokenizer.json falls back to qwen35 like serve.
        let dir = write_fixture(
            "bad-config",
            &["a".to_string()],
            &[],
            &[1],
            Some("not json"),
        );
        let tokenizer = Tokenizer::from_dir(dir.path()).unwrap();
        assert_eq!(tokenizer.pre(), "qwen35");
    }

    #[test]
    fn heap_bpe_agrees_with_scan_bpe_on_long_ranked_input() {
        let mut tokens: Vec<String> = (b'a'..=b'f').map(|b| (b as char).to_string()).collect();
        let mut merges = Vec::new();
        for pair in [
            ("a", "b"),
            ("ab", "c"),
            ("abc", "d"),
            ("c", "d"),
            ("cd", "e"),
            ("d", "e"),
            ("e", "f"),
        ] {
            let merged = format!("{}{}", pair.0, pair.1);
            if !tokens.contains(&merged) {
                tokens.push(merged);
            }
            merges.push(format!("{} {}", pair.0, pair.1));
        }
        let tokenizer =
            Tokenizer::new(tokens, merges, vec![], TokenizerOptions::default()).unwrap();
        for unit in ["abcdef", "abcde", "abcdf", "abdef", "abcdefcd", "efabcdef"] {
            let word = unit.repeat(12);
            assert_eq!(tokenizer.bpe(&word), tokenizer.bpe_heap(&word), "{unit}");
        }
        assert!(tokenizer.bpe(&"abcdef".repeat(12)).len() > 1);
    }

    #[test]
    fn gguf_extraction_matches_python_bitinf_reference() {
        let bytes = gguf_tokenizer_fixture();
        let file = GgufFile::parse(&bytes).unwrap();
        assert_eq!(file.token_types(), Some(toy_parts().2));
        assert_eq!(file.chat_template(), Some(GGUF_CHAT_TEMPLATE));

        let tokenizer = Tokenizer::from_gguf_file(&file).unwrap();
        assert_eq!(tokenizer.vocab_size(), 270);
        assert_eq!(tokenizer.pre(), "qwen35");
        assert_eq!(
            tokenizer.special_ids().get("tokenizer.ggml.bos_token_id"),
            Some(&0)
        );
        assert_eq!(
            tokenizer.special_ids().get("tokenizer.ggml.eos_token_id"),
            Some(&266)
        );
        // Vectors observed from terminal/tools/upstream_tokenizer.py
        // Tokenizer.from_gguf() over the identical metadata at 4f07a6b18.
        assert_eq!(tokenizer.encode("there", false).unwrap(), [257, 114, 101]);
        assert_eq!(tokenizer.encode("the", false).unwrap(), [257]);
        assert_eq!(tokenizer.encode("<think>", false).unwrap(), [267]);
        assert_eq!(
            tokenizer.encode("<|im_end|>", false).unwrap(),
            [60, 124, 105, 109, 95, 101, 110, 100, 124, 62]
        );
        assert_eq!(tokenizer.encode("<|im_end|>", true).unwrap(), [266]);

        let dir = TempDir::new("gguf-load");
        let path = dir.path().join("tokenizer.gguf");
        fs::write(&path, &bytes).unwrap();
        let from_path = Tokenizer::from_gguf(&path).unwrap();
        assert_eq!(from_path.tokens(), tokenizer.tokens());
        assert_eq!(from_path.merges(), tokenizer.merges());
        assert_eq!(from_path.token_types(), tokenizer.token_types());
        assert_eq!(from_path.special_ids(), tokenizer.special_ids());
        assert_eq!(
            from_path.encode("there", false),
            tokenizer.encode("there", false)
        );
    }

    #[test]
    fn gguf_extraction_reports_missing_and_unsupported_metadata() {
        let (tokens, merges, _) = toy_parts();
        let missing = gguf_with(vec![
            gguf_meta_string("tokenizer.ggml.model", "gpt2"),
            gguf_meta_string("tokenizer.ggml.pre", "qwen35"),
        ]);
        let file = GgufFile::parse(&missing).unwrap();
        assert_eq!(
            Tokenizer::from_gguf_file(&file),
            Err(TokenizerError::MissingGgufTokenizer {
                keys: vec![
                    "tokenizer.ggml.tokens".to_string(),
                    "tokenizer.ggml.merges".to_string()
                ]
            })
        );

        let wrong_model = gguf_with(vec![
            gguf_meta_string("tokenizer.ggml.model", "llama"),
            gguf_meta_string_array("tokenizer.ggml.tokens", &tokens),
            gguf_meta_string_array("tokenizer.ggml.merges", &merges),
        ]);
        let file = GgufFile::parse(&wrong_model).unwrap();
        assert_eq!(
            Tokenizer::from_gguf_file(&file),
            Err(TokenizerError::UnsupportedTokenizerModel {
                model: Some("llama".to_string())
            })
        );

        let bad_types = gguf_with(vec![
            gguf_meta_string("tokenizer.ggml.model", "gpt2"),
            gguf_meta_string_array("tokenizer.ggml.tokens", &tokens),
            gguf_meta_string_array("tokenizer.ggml.merges", &merges),
            gguf_meta_string_array("tokenizer.ggml.token_type", &tokens),
        ]);
        let file = GgufFile::parse(&bad_types).unwrap();
        assert!(matches!(
            Tokenizer::from_gguf_file(&file),
            Err(TokenizerError::InvalidTokenTypes { .. })
        ));

        let unsupported_pre = gguf_with(vec![
            gguf_meta_string("tokenizer.ggml.model", "gpt2"),
            gguf_meta_string("tokenizer.ggml.pre", "qwen5"),
            gguf_meta_string_array("tokenizer.ggml.tokens", &tokens),
            gguf_meta_string_array("tokenizer.ggml.merges", &merges),
        ]);
        let file = GgufFile::parse(&unsupported_pre).unwrap();
        assert!(matches!(
            Tokenizer::from_gguf_file(&file),
            Err(TokenizerError::UnknownPreTokenizer(ref name)) if name == "qwen5"
        ));
    }

    #[test]
    fn gguf_extraction_writes_roundtrippable_pack() {
        let dir = TempDir::new("gguf-extract");
        let path = dir.path().join("tokenizer.gguf");
        fs::write(&path, gguf_tokenizer_fixture()).unwrap();
        let out = TempDir::new("gguf-extract-out");
        let extracted = Tokenizer::extract_gguf(&path, out.path()).unwrap();
        assert_eq!(extracted.tokenizer_dir, out.path().join("tokenizer"));
        assert_eq!(extracted.model, "gpt2");
        assert_eq!(extracted.pre, "qwen35");
        assert_eq!(extracted.vocab_size, 270);
        assert_eq!(extracted.n_merges, 10);
        assert_eq!(
            extracted.special_ids.get("tokenizer.ggml.eos_token_id"),
            Some(&266)
        );
        assert!(!extracted.add_bos_token);
        assert!(!extracted.ignore_merges);
        assert!(extracted.chat_template);
        for name in [
            "vocab.json",
            "merges.txt",
            "token_type.json",
            "tokenizer.json",
            "chat_template.jinja",
        ] {
            assert!(extracted.tokenizer_dir.join(name).is_file(), "{name}");
        }
        assert_eq!(
            fs::read_to_string(extracted.tokenizer_dir.join("chat_template.jinja")).unwrap(),
            GGUF_CHAT_TEMPLATE
        );
        let config: Value = serde_json::from_slice(
            &fs::read(extracted.tokenizer_dir.join("tokenizer.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(config["pre"], "qwen35");
        assert_eq!(config["vocab_size"], 270);
        assert_eq!(config["n_merges"], 10);
        assert_eq!(config["special_ids"]["tokenizer.ggml.eos_token_id"], 266);

        let reloaded = Tokenizer::from_dir(&extracted.tokenizer_dir).unwrap();
        let reference = Tokenizer::from_gguf(&path).unwrap();
        assert_eq!(reloaded.tokens(), reference.tokens());
        assert_eq!(reloaded.merges(), reference.merges());
        assert_eq!(reloaded.token_types(), reference.token_types());
        assert_eq!(reloaded.special_ids(), reference.special_ids());
        for text in ["the", "<think>", "<|im_end|>", "Hello, world!", "café"] {
            assert_eq!(reloaded.encode(text, true), reference.encode(text, true));
            assert_eq!(reloaded.encode(text, false), reference.encode(text, false));
        }
    }

    #[test]
    fn hf_tokenizer_json_loading_matches_python_reference() {
        let dir = TempDir::new("hf-load");
        fs::write(dir.path().join("tokenizer.json"), hf_tokenizer_fixture()).unwrap();
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"eos_token": {"content": "<|im_end|>"}}"#,
        )
        .unwrap();
        let tokenizer = Tokenizer::from_hf(dir.path(), "qwen35", BTreeMap::new()).unwrap();
        assert_eq!(
            tokenizer.tokens(),
            ["a", "b", "ab", "<|im_end|>", "<think>"]
        );
        assert_eq!(tokenizer.token_types(), &[1, 1, 1, 3, 4]);
        assert_eq!(tokenizer.merges(), ["a b"]);
        assert!(!tokenizer.ignore_merges());
        assert_eq!(
            tokenizer.special_ids().get("tokenizer.ggml.eos_token_id"),
            Some(&3)
        );
        // Vectors observed from terminal/tools/upstream_tokenizer.py
        // Tokenizer.from_hf() on this same synthetic tokenizer.json.
        assert_eq!(tokenizer.encode("ab", false).unwrap(), [2]);
        assert_eq!(tokenizer.encode("<|im_end|>", true).unwrap(), [3]);
        assert_eq!(tokenizer.encode("<think>", false).unwrap(), [4]);
        assert_eq!(tokenizer.encode("<think>", true).unwrap(), [4]);
        let gpt4o =
            Tokenizer::from_hf(dir.path().join("tokenizer.json"), "gpt-4o", BTreeMap::new())
                .unwrap();
        assert_eq!(gpt4o.pre(), "gpt-4o");
        assert!(gpt4o.ignore_merges());

        // Explicit special_ids suppress the tokenizer_config.json EOS fallback.
        let explicit = BTreeMap::from([("custom".to_string(), 2)]);
        let tokenizer = Tokenizer::from_hf(dir.path(), "qwen35", explicit).unwrap();
        assert_eq!(tokenizer.special_ids().get("custom"), Some(&2));
        assert!(!tokenizer
            .special_ids()
            .contains_key("tokenizer.ggml.eos_token_id"));
    }

    #[test]
    fn hf_tokenizer_json_supports_pair_merges_and_ignore_merges() {
        let dir = TempDir::new("hf-pairs");
        fs::write(
            dir.path().join("tokenizer.json"),
            r#"{
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1, "ab": 2, "abc": 3},
                    "merges": [["a", "b"]],
                    "ignore_merges": true
                }
            }"#,
        )
        .unwrap();
        let tokenizer = Tokenizer::from_hf(dir.path(), "qwen35", BTreeMap::new()).unwrap();
        assert_eq!(tokenizer.merges(), ["a b"]);
        assert!(tokenizer.ignore_merges());
        assert_eq!(tokenizer.encode("abc", false).unwrap(), [3]);

        let unsupported = TempDir::new("hf-unsupported");
        fs::write(
            unsupported.path().join("tokenizer.json"),
            hf_tokenizer_fixture(),
        )
        .unwrap();
        assert!(matches!(
            Tokenizer::from_hf(unsupported.path(), "qwen5", BTreeMap::new()),
            Err(TokenizerError::UnknownPreTokenizer(ref name)) if name == "qwen5"
        ));

        let non_bpe = TempDir::new("hf-non-bpe");
        fs::write(
            non_bpe.path().join("tokenizer.json"),
            r#"{"model": {"type": "Unigram", "vocab": {}, "merges": []}}"#,
        )
        .unwrap();
        assert!(matches!(
            Tokenizer::from_hf(non_bpe.path(), "qwen35", BTreeMap::new()),
            Err(TokenizerError::InvalidTokenizerJson { .. })
        ));

        let holes = TempDir::new("hf-holes");
        fs::write(
            holes.path().join("tokenizer.json"),
            r#"{"model": {"type": "BPE", "vocab": {"a": 0, "b": 2}, "merges": []}}"#,
        )
        .unwrap();
        let error = Tokenizer::from_hf(holes.path(), "qwen35", BTreeMap::new()).unwrap_err();
        assert_eq!(
            error,
            TokenizerError::InvalidTokenizerJson {
                message: "tokenizer.json leaves 1 ids without a token (first 1)".to_string()
            }
        );
    }

    #[test]
    fn hf_extraction_writes_roundtrippable_pack_with_template() {
        let source = TempDir::new("hf-extract-src");
        fs::write(source.path().join("tokenizer.json"), hf_tokenizer_fixture()).unwrap();
        fs::write(
            source.path().join("tokenizer_config.json"),
            r#"{"eos_token": "<|im_end|>"}"#,
        )
        .unwrap();
        fs::write(
            source.path().join("chat_template.jinja"),
            "{{ messages[0].content }}",
        )
        .unwrap();
        let out = TempDir::new("hf-extract-out");
        let extracted =
            Tokenizer::extract_hf(source.path(), out.path(), "qwen35", BTreeMap::new()).unwrap();
        assert_eq!(extracted.tokenizer_dir, out.path().join("tokenizer"));
        assert_eq!(extracted.vocab_size, 5);
        assert_eq!(extracted.n_merges, 1);
        assert!(extracted.chat_template);
        assert_eq!(
            fs::read_to_string(extracted.tokenizer_dir.join("chat_template.jinja")).unwrap(),
            "{{ messages[0].content }}"
        );
        let reloaded = Tokenizer::from_dir(&extracted.tokenizer_dir).unwrap();
        let reference = Tokenizer::from_hf(source.path(), "qwen35", BTreeMap::new()).unwrap();
        assert_eq!(reloaded.tokens(), reference.tokens());
        assert_eq!(reloaded.merges(), reference.merges());
        assert_eq!(reloaded.token_types(), reference.token_types());
        assert_eq!(reloaded.special_ids(), reference.special_ids());
        assert_eq!(reloaded.encode("ab", false).unwrap(), [2]);
        assert_eq!(reloaded.encode("<|im_end|>", true).unwrap(), [3]);
        assert_eq!(reloaded.encode("<think>", false).unwrap(), [4]);
    }

    #[test]
    fn remaining_family_pretokenizers_match_python_bitinf_reference() {
        let tokenizer = |pre: &str| {
            Tokenizer::new(
                vec![],
                vec![],
                vec![],
                TokenizerOptions {
                    pre: pre.to_string(),
                    ..TokenizerOptions::default()
                },
            )
            .unwrap()
        };
        // Pieces observed from Upstream's `_split` at checkout ccc6c991.
        let deepseek_cases: &[(&str, &[&str])] = &[
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            ("你好，世界", &["你好", "，", "世界"]),
            ("1234567890", &["123", "456", "789", "0"]),
            ("abc123def", &["abc", "123", "def"]),
            ("foo_bar-baz/qux", &["foo", "_bar", "-baz", "/qux"]),
            ("!!!hello", &["!!!", "hello"]),
            ("A1B2C3", &["A", "1", "B", "2", "C", "3"]),
            (
                "def f(x):\n\treturn x\n",
                &["def", " f", "(x", "):\n", "\treturn", " x", "\n"],
            ),
            ("👩🏽‍💻", &["👩🏽", "\u{200d}", "💻"]),
        ];
        for pre in ["deepseek3", "hy_v4"] {
            let tokenizer = tokenizer(pre);
            assert!(!tokenizer.ignore_merges());
            for (text, expected) in deepseek_cases {
                assert_eq!(&tokenizer.pretokenize(text), expected, "{pre} {text:?}");
            }
        }

        let o200k_cases: &[(&str, &[&str])] = &[
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            ("don't", &["don't"]),
            ("we're", &["we're"]),
            ("I'LL", &["I'LL"]),
            ("1234567890", &["123", "456", "789", "0"]),
            ("你好，世界", &["你好", "，世界"]),
            ("abc123def", &["abc", "123", "def"]),
            ("👩🏽‍💻", &["👩🏽‍💻"]),
        ];
        for pre in ["o200k", "o200k_base", "gpt-4o", "inkling", "inkling2"] {
            let tokenizer = tokenizer(pre);
            assert!(tokenizer.ignore_merges());
            for (text, expected) in o200k_cases {
                assert_eq!(&tokenizer.pretokenize(text), expected, "{pre} {text:?}");
            }
        }

        let ling_cases: &[(&str, &[&str])] = &[
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            ("don't", &["don", "'t"]),
            ("we're", &["we", "'re"]),
            ("I'LL", &["I", "'LL"]),
            (
                "1234567890",
                &["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
            ),
            ("abc123def", &["abc", "1", "2", "3", "def"]),
            ("你好，世界", &["你好", "，世界"]),
            ("ⅠⅡⅢ", &["Ⅰ", "Ⅱ", "Ⅲ"]),
            ("e\u{301}", &["e", "\u{301}"]),
            ("👩🏽‍💻", &["👩🏽‍💻"]),
        ];
        let ling = tokenizer("ling32");
        assert!(!ling.ignore_merges());
        for (text, expected) in ling_cases {
            assert_eq!(&ling.pretokenize(text), expected, "ling32 {text:?}");
        }
    }

    #[test]
    fn nfc_normalization_matches_python_unicodedata() {
        let cases: &[(&str, &str)] = &[
            ("e\u{301}", "é"),
            ("e\u{301}\u{301}", "é\u{301}"),
            ("a\u{308}\u{323}", "ạ\u{308}"),
            ("\u{212B}", "Å"),
            ("\u{1100}\u{1161}", "가"),
            ("\u{1100}\u{1161}\u{11A8}", "각"),
            ("\u{1E9B}\u{323}", "ẛ\u{323}"),
            ("café", "café"),
            ("你好", "你好"),
        ];
        for (input, expected) in cases {
            assert_eq!(&nfc_normalize(input), expected, "{input:?}");
        }

        let (tokens, merges, types) = toy_parts();
        let tokenizer = Tokenizer::new(
            tokens,
            merges,
            types,
            TokenizerOptions {
                pre: "ling32".to_string(),
                normalizer: Some("nfc".to_string()),
                ..TokenizerOptions::default()
            },
        )
        .unwrap();
        assert!(tokenizer.normalizes_nfc());
        assert_eq!(
            tokenizer.encode("e\u{301}", false).unwrap(),
            tokenizer.encode("é", false).unwrap()
        );
        assert_eq!(
            tokenizer.encode("\u{1100}\u{1161}", false).unwrap(),
            tokenizer.encode("가", false).unwrap()
        );
    }

    #[test]
    fn hf_auto_infers_pretokenizer_and_normalizer() {
        let dir = TempDir::new("hf-auto");
        fs::write(
            dir.path().join("tokenizer.json"),
            r#"{
                "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [{
                        "type": "Split",
                        "pattern": {"Regex": "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"},
                        "behavior": "Isolated",
                        "invert": false
                    }]
                },
                "normalizer": {"type": "NFC"}
            }"#,
        )
        .unwrap();
        let tokenizer = Tokenizer::from_hf_auto(dir.path(), BTreeMap::new()).unwrap();
        assert_eq!(tokenizer.pre(), "ling32");
        assert_eq!(tokenizer.normalizer(), Some("nfc"));
        assert!(tokenizer.normalizes_nfc());
        assert_eq!(tokenizer.encode("ab", false).unwrap(), [2]);

        let qwen_dir = TempDir::new("hf-auto-qwen");
        fs::write(
            qwen_dir.path().join("tokenizer.json"),
            r#"{
                "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
                "pre_tokenizer": {
                    "type": "Split",
                    "pattern": {"Regex": "[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}"},
                    "behavior": "Isolated"
                }
            }"#,
        )
        .unwrap();
        let tokenizer = Tokenizer::from_hf_auto(qwen_dir.path(), BTreeMap::new()).unwrap();
        assert_eq!(tokenizer.pre(), "qwen35");
        assert_eq!(tokenizer.normalizer(), None);

        let unsupported_dir = TempDir::new("hf-auto-nfkc");
        fs::write(
            unsupported_dir.path().join("tokenizer.json"),
            r#"{
                "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
                "normalizer": {"type": "NFKC"}
            }"#,
        )
        .unwrap();
        assert_eq!(
            Tokenizer::from_hf_auto(unsupported_dir.path(), BTreeMap::new()),
            Err(TokenizerError::InvalidNormalizer("NFKC".to_string()))
        );
    }

    #[test]
    fn gguf_extraction_edge_cases_match_reference_pack_fields() {
        let (tokens, merges, _) = toy_parts();
        let dir = TempDir::new("gguf-edge");
        let path = dir.path().join("tokenizer.gguf");
        fs::write(
            &path,
            gguf_with(vec![
                gguf_meta_string("tokenizer.ggml.model", "gpt2"),
                gguf_meta_string("tokenizer.ggml.pre", "hy_v4"),
                gguf_meta_string_array("tokenizer.ggml.tokens", &tokens),
                gguf_meta_string_array("tokenizer.ggml.merges", &merges),
                gguf_meta_u32("tokenizer.ggml.bos_token_id", 0),
                gguf_meta_u32("tokenizer.ggml.eos_token_id", 266),
            ]),
        )
        .unwrap();
        let tokenizer = Tokenizer::from_gguf(&path).unwrap();
        assert_eq!(tokenizer.special_ids().get("bos"), Some(&0));
        assert_eq!(tokenizer.special_ids().get("eos"), Some(&266));
        assert_eq!(
            tokenizer.special_ids().get("tokenizer.ggml.eos_token_id"),
            Some(&266)
        );
        assert!(tokenizer.token_types().is_empty());

        let out = TempDir::new("gguf-edge-out");
        let extracted = Tokenizer::extract_gguf(&path, out.path()).unwrap();
        assert!(!extracted.chat_template);
        assert_eq!(extracted.special_ids.get("eos"), Some(&266));
        assert!(!extracted
            .tokenizer_dir
            .join("chat_template.jinja")
            .is_file());
        assert_eq!(
            fs::read_to_string(extracted.tokenizer_dir.join("token_type.json")).unwrap(),
            "null\n"
        );
        let config: Value = serde_json::from_slice(
            &fs::read(extracted.tokenizer_dir.join("tokenizer.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(config["pre"], "hy_v4");
        assert_eq!(config["pre_pattern"], QWEN35_PATTERN);
        assert!(config["normalizer"].is_null());
        let reloaded = Tokenizer::from_dir(&extracted.tokenizer_dir).unwrap();
        assert_eq!(reloaded.pre(), "hy_v4");
        assert!(reloaded.token_types().is_empty());
        assert_eq!(
            reloaded.encode("1234567890", false),
            tokenizer.encode("1234567890", false)
        );

        let o200k_dir = TempDir::new("gguf-edge-o200k");
        let o200k_path = o200k_dir.path().join("tokenizer.gguf");
        fs::write(
            &o200k_path,
            gguf_with(vec![
                gguf_meta_string("tokenizer.ggml.model", "gpt2"),
                gguf_meta_string("tokenizer.ggml.pre", "o200k_base"),
                gguf_meta_string_array("tokenizer.ggml.tokens", &tokens),
                gguf_meta_string_array("tokenizer.ggml.merges", &merges),
            ]),
        )
        .unwrap();
        let o200k_out = TempDir::new("gguf-edge-o200k-out");
        let extracted = Tokenizer::extract_gguf(&o200k_path, o200k_out.path()).unwrap();
        assert!(extracted.ignore_merges);
        let config: Value = serde_json::from_slice(
            &fs::read(extracted.tokenizer_dir.join("tokenizer.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(config["pre"], "o200k_base");
        assert_eq!(config["pre_pattern"], O200K_PATTERN);
        assert_eq!(
            config["pre_pattern_source"],
            "o200k / Inkling-2-Mini pre_tokenizer"
        );
        assert!(config["ignore_merges"].as_bool().unwrap());
    }

    #[test]
    fn encode_with_plain_protects_special_literal_spans() {
        let tokenizer = toy_tokenizer();
        let ordinary = tokenizer.encode("<|im_end|>", false).unwrap();
        assert_eq!(
            tokenizer
                .encode_with_plain("<|im_end|>", true, &[(0, 10)])
                .unwrap(),
            ordinary,
            "a type-3 literal inside a plain span is ordinary text"
        );
        let user_defined = tokenizer.encode("<think>", true).unwrap();
        assert_eq!(user_defined, [267]);
        let protected = tokenizer
            .encode_with_plain("<think>", true, &[(0, 7)])
            .unwrap();
        assert_ne!(protected, [267]);
        assert_eq!(tokenizer.decode(&protected).unwrap(), "<think>");

        let mixed = tokenizer
            .encode_with_plain("<think> <|im_end|>", true, &[(0, 7)])
            .unwrap();
        assert!(!mixed.contains(&267), "{mixed:?}");
        assert_eq!(
            mixed.last(),
            Some(&266),
            "the un-protected literal stays special"
        );

        let unicode = "你好<|im_end|>";
        assert_eq!(
            tokenizer
                .encode_with_plain(unicode, true, &[(2, 12)])
                .unwrap(),
            tokenizer.encode(unicode, false).unwrap(),
            "plain spans use Python character indices, not byte offsets"
        );

        // Invalid or out-of-range spans are clamped/ignored.
        assert_eq!(
            tokenizer
                .encode_with_plain("<|im_end|>", true, &[(99, 120), (5, 5)])
                .unwrap(),
            [266]
        );
    }

    #[test]
    fn control_tokens_and_pack_loader_expose_local_serve_inputs() {
        let (tokens, merges, types) = toy_parts();
        let dir = write_fixture("pack-loader", &tokens, &merges, &types, None);
        let tokenizer = Tokenizer::from_dir(dir.path()).unwrap();
        assert_eq!(
            tokenizer.control_tokens(),
            ["<|im_end|>", "<|a|>", "<|a|>zz"]
        );
        assert_eq!(tokenizer.user_defined_tokens(), ["<think>"]);
        assert_eq!(
            tokenizer.special_token_literals(),
            ["<|im_end|>", "<think>", "<|a|>", "<|a|>zz"]
        );

        let pack = Tokenizer::load_pack(dir.path()).unwrap();
        assert_eq!(pack.chat_template, None);
        assert_eq!(pack.tokenizer.tokens(), tokenizer.tokens());
        fs::write(
            dir.path().join("chat_template.jinja"),
            "{{ messages[0].content }}",
        )
        .unwrap();
        let pack = Tokenizer::load_pack(dir.path()).unwrap();
        assert_eq!(
            pack.chat_template.as_deref(),
            Some("{{ messages[0].content }}")
        );
    }

    #[test]
    fn prompt_encoder_matches_python_reference_and_direct_encode() {
        let tokenizer = Arc::new(toy_tokenizer());
        let encoder = PromptEncoder::new(Arc::clone(&tokenizer), 4);
        let first = format!("<|im_end|>{}<think>tail", "the ".repeat(30));
        let second = format!("<|im_end|>{}<think>tail2", "the ".repeat(30));
        let third = format!("<|im_end|>{}<think>zz", "the ".repeat(30));
        let fourth = format!("<|im_end|>{}<think>zz<|im_end|>", "the ".repeat(30));
        // Python Upstream PromptEncoder on the identical toy vocabulary:
        // last_reused values 0, 10, 10, 10; token counts 66, 67, 64, 65;
        // first ids [266, 257, 32], last ids [97, 105, 108] for prompt 1.
        let expected_reused = [0, 10, 10, 10];
        let expected_lengths = [66, 67, 64, 65];
        for (index, prompt) in [&first, &second, &third, &fourth].into_iter().enumerate() {
            let got = encoder.encode(prompt, &[], true).unwrap();
            let direct = tokenizer.encode(prompt, true).unwrap();
            assert_eq!(got, direct, "prompt {index}");
            assert_eq!(
                encoder.last_reused(),
                expected_reused[index],
                "prompt {index}"
            );
            assert_eq!(got.len(), expected_lengths[index], "prompt {index}");
        }

        let ids = encoder.encode_prompt(&first).unwrap();
        assert_eq!(ids[..3], [266, 257, 32]);
        assert_eq!(ids[ids.len() - 3..], [97, 105, 108]);
        assert_eq!(encoder.encode(&first, &[], false).unwrap(), ids);
    }

    #[test]
    fn prompt_encoder_read_only_mutation_forget_and_margin() {
        let tokenizer = Arc::new(toy_tokenizer());
        let encoder = PromptEncoder::new(Arc::clone(&tokenizer), 2);
        let prompt = format!("<|im_end|>{}x<think>tail", "the ".repeat(20));
        assert_eq!(encoder.entries_len(), 0);
        let got = encoder.encode(&prompt, &[], false).unwrap();
        assert_eq!(got, tokenizer.encode(&prompt, true).unwrap());
        assert_eq!(encoder.entries_len(), 0, "store=false writes nothing");

        assert_eq!(
            encoder.encode(&prompt, &[], true).unwrap(),
            tokenizer.encode(&prompt, true).unwrap()
        );
        assert_eq!(encoder.entries_len(), 1);
        let original = encoder.encode_prompt(&prompt).unwrap();
        let mut returned = original.clone();
        returned[0] = u32::MAX;
        returned.push(u32::MAX);
        assert_eq!(
            encoder.encode_prompt(&prompt).unwrap(),
            tokenizer.encode(&prompt, true).unwrap(),
            "cached ids are not aliased to returned vectors"
        );
        encoder.forget(&original);
        assert_eq!(encoder.entries_len(), 0);

        let overlapping = PromptEncoder::new(Arc::clone(&tokenizer), 3);
        let a = format!("x<|a|>y{}q", "<|a|>".repeat(3));
        let b = format!("x<|a|>y{}zz", "<|a|>".repeat(3));
        assert_eq!(
            overlapping.encode(&a, &[], true).unwrap(),
            tokenizer.encode(&a, true).unwrap()
        );
        assert_eq!(
            overlapping.encode(&b, &[], true).unwrap(),
            tokenizer.encode(&b, true).unwrap()
        );
        assert!(overlapping.last_reused() > 0);

        let plain_prompt = "你好<think>tail";
        let plain_encoder = PromptEncoder::new(tokenizer.clone(), 2);
        assert_eq!(
            plain_encoder.encode(plain_prompt, &[(2, 9)], true).unwrap(),
            tokenizer
                .encode_with_plain(plain_prompt, true, &[(2, 9)])
                .unwrap()
        );
    }

    #[test]
    fn hf_regex_inference_covers_all_known_families() {
        let ling32 = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
        let qwen2 = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let deepseek_tail = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;
        let cases = vec![
            (
                "qwen35",
                json!({"type": "Split", "pattern": {"Regex": QWEN35_PATTERN}}),
            ),
            (
                "qwen2",
                json!({"type": "Split", "pattern": {"Regex": qwen2}}),
            ),
            (
                "ling32",
                json!({"type": "Split", "pattern": {"Regex": ling32}}),
            ),
            (
                "o200k",
                json!({"type": "Split", "pattern": {"Regex": O200K_PATTERN}}),
            ),
            (
                "deepseek3",
                json!({"type": "Sequence", "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": r"\p{N}{1,3}"}},
                    {"type": "Split", "pattern": {"Regex": "[一-龥぀-ゟ゠-ヿ]+"}},
                    {"type": "Split", "pattern": {"Regex": deepseek_tail}}
                ]}),
            ),
        ];
        for (expected, pre_tokenizer) in cases {
            let dir = TempDir::new(expected);
            let mut config = json!({
                "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]},
                "pre_tokenizer": pre_tokenizer
            });
            if expected == "qwen2" {
                config["normalizer"] = json!({
                    "type": "Sequence",
                    "normalizers": [{"type": "NFC"}]
                });
            }
            fs::write(
                dir.path().join("tokenizer.json"),
                serde_json::to_vec(&config).unwrap(),
            )
            .unwrap();
            let tokenizer = Tokenizer::from_hf_auto(dir.path(), BTreeMap::new()).unwrap();
            assert_eq!(tokenizer.pre(), expected, "{expected}");
            assert_eq!(tokenizer.encode("ab", false).unwrap(), [2]);
            if matches!(expected, "o200k" | "ling32") {
                assert!(tokenizer.ignore_merges() || expected == "ling32");
            }
            if expected == "qwen2" {
                assert_eq!(tokenizer.normalizer(), Some("nfc"));
                assert!(tokenizer.normalizes_nfc());
            }
        }
    }

    #[test]
    fn directory_load_accepts_full_hf_tokenizer_json_without_token_type() {
        let dir = TempDir::new("hf-dir");
        let qwen2_pattern = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        let config = json!({
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "ab": 2},
                "merges": ["a b"]
            },
            "added_tokens": [
                {"id": 3, "content": "<|im_end|>", "special": true},
                {"id": 4, "content": "<think>", "special": false}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": qwen2_pattern}},
                    {"type": "ByteLevel"}
                ]
            }
        });
        fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"eos_token":"<|im_end|>"}"#,
        )
        .unwrap();
        assert!(!dir.path().join("token_type.json").is_file());
        let tokenizer = Tokenizer::from_dir(dir.path()).unwrap();
        assert_eq!(tokenizer.pre(), "qwen2");
        assert_eq!(tokenizer.token_types(), &[1, 1, 1, 3, 4]);
        assert_eq!(
            tokenizer
                .decode(&tokenizer.encode("ab", true).unwrap())
                .unwrap(),
            "ab"
        );
        assert_eq!(tokenizer.encode("<|im_end|>", true).unwrap(), [3]);
        assert_eq!(tokenizer.encode("<think>", false).unwrap(), [4]);
        assert_eq!(
            tokenizer.special_ids().get("tokenizer.ggml.eos_token_id"),
            Some(&3)
        );
    }

    #[test]
    fn real_qwen25_tokenizer_fixture_live_when_present() {
        let tokenizer_dir = Path::new("/tmp/bitinf-real-model/tokenizer");
        let tokenizer_json = tokenizer_dir.join("tokenizer.json");
        if !tokenizer_json.is_file() {
            eprintln!(
                "skipping real Qwen2.5 tokenizer fixture (missing {})",
                tokenizer_json.display()
            );
            return;
        }
        let tokenizer = Tokenizer::from_dir(tokenizer_dir).expect("real tokenizer dir loads");
        assert_eq!(tokenizer.pre(), "qwen2");
        assert_eq!(tokenizer.normalizer(), Some("nfc"));
        assert_eq!(tokenizer.vocab_size(), 151_665);
        assert_eq!(
            tokenizer.special_ids().get("tokenizer.ggml.eos_token_id"),
            Some(&151645)
        );
        assert_eq!(tokenizer.special_token_id("<|im_end|>"), Some(151645));
        assert_eq!(tokenizer.special_token_id("<|im_start|>"), Some(151644));
        // Vectors from Upstream's Tokenizer.from_hf(tokenizer.json, 'qwen2', {})
        // on this exact Qwen2.5-0.5B-Instruct tokenizer.
        let cases: &[(&str, &[u32])] = &[
            ("Hello, world!", &[9707, 11, 1879, 0]),
            ("你好，世界", &[108386, 3837, 99489]),
            ("  leading and trailing  ", &[220, 6388, 323, 27748, 256]),
            ("a\n\n\nb", &[64, 1406, 65]),
            (
                "def f(x):\n\treturn x  # comment\n",
                &[750, 282, 2075, 982, 853, 856, 220, 671, 3980, 198],
            ),
            ("👩🏽‍💻", &[145233, 145375, 378, 235, 145851]),
            ("1234567890", &[16, 17, 18, 19, 20, 21, 22, 23, 24, 15]),
        ];
        for (text, expected) in cases {
            let ids = tokenizer.encode(text, false).unwrap();
            assert_eq!(&ids, expected, "{text:?}");
            assert_eq!(tokenizer.decode(&ids).unwrap(), *text, "{text:?}");
        }
        assert_eq!(
            tokenizer.encode("<|im_end|>", false).unwrap(),
            [27, 91, 318, 6213, 91, 29]
        );
        assert_eq!(tokenizer.encode("<|im_end|>", true).unwrap(), [151645]);
        assert_eq!(
            tokenizer
                .encode("x<|im_start|>user\nhi<|im_end|>", true)
                .unwrap(),
            [87, 151644, 872, 198, 6023, 151645]
        );
        assert_eq!(
            tokenizer
                .decode(
                    &tokenizer
                        .encode("<|im_start|>user\nhi<|im_end|>", true)
                        .unwrap()
                )
                .unwrap(),
            "<|im_start|>user\nhi<|im_end|>"
        );
        // The HF normalizer is NFC: decomposed input encodes like composed.
        assert_eq!(
            tokenizer.encode("e\u{301}", false).unwrap(),
            tokenizer.encode("é", false).unwrap()
        );
        assert_eq!(
            tokenizer
                .decode(&tokenizer.encode("e\u{301}", false).unwrap())
                .unwrap(),
            "é"
        );

        let gguf_path = "/tmp/bitinf-real-model/qwen2.5-0.5b-instruct-q4_k_m.gguf";
        if !Path::new(gguf_path).is_file() {
            eprintln!("skipping real Qwen2.5 GGUF tokenizer fixture");
            return;
        }
        let gguf = Tokenizer::from_gguf(Path::new(gguf_path)).expect("real GGUF tokenizer loads");
        assert_eq!(gguf.pre(), "qwen2");
        assert_eq!(gguf.vocab_size(), 151_936);
        assert_eq!(
            gguf.special_ids().get("tokenizer.ggml.eos_token_id"),
            Some(&151645)
        );
        assert_eq!(
            gguf.special_ids().get("tokenizer.ggml.bos_token_id"),
            Some(&151643)
        );
        assert_eq!(
            gguf.special_ids().get("tokenizer.ggml.padding_token_id"),
            Some(&151643)
        );
        assert_eq!(&gguf.tokens()[..tokenizer.vocab_size()], tokenizer.tokens());
        assert_eq!(gguf.merges(), tokenizer.merges());
        // GGUF adds 271 [PAD...] tokens after the HF vocabulary; the shared
        // prefix types agree except the six added tokens HF marks non-special
        // (type 4) while this GGUF marks CONTROL (type 3).
        assert_eq!(
            &gguf.token_types()[..151_659],
            &tokenizer.token_types()[..151_659]
        );
        for (text, expected) in cases {
            assert_eq!(
                gguf.encode(text, false).unwrap(),
                *expected,
                "GGUF {text:?}"
            );
            assert_eq!(gguf.decode(expected).unwrap(), *text, "GGUF {text:?}");
        }
        assert_eq!(gguf.encode("<|im_end|>", true).unwrap(), [151645]);
        assert_eq!(
            gguf.encode("x<|im_start|>user\nhi<|im_end|>", true)
                .unwrap(),
            [87, 151644, 872, 198, 6023, 151645]
        );
    }
}
