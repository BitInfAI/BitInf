//! Deterministic token sampling, ported from the sampling keys the reference server
//! forwards to its engine and from its stop handling.
//!
//! Reference behavior (baseline checkout, `terminal/serve/`):
//! - `server.py::sampling_keys` forwards `temperature`, `top_p`,
//!   `top_k`, `min_p`, `penalty_repeat` (`repetition_penalty`), `penalty_freq`
//!   (`frequency_penalty`), `penalty_present` (`presence_penalty`),
//!   `penalty_last_n` and `seed`.
//!   * `temperature == 0` (or absent) is greedy; `temperature > 0` samples.
//!   * `top_p` only matters below 1.0; `top_k` is clamped to at most 64
//!     candidates, with 0 meaning "no extra cut" in this port.
//!   * `min_p` only matters in `(0, 1]`.
//!   * penalties are forwarded only when non-neutral (`penalty_repeat != 1`,
//!     `penalty_freq != 0`, `penalty_present != 0`), and then `penalty_last_n`
//!     defaults to 64 when absent or non-positive.
//!   * only a positive `seed` is forwarded; this port keeps seed 0 as a
//!     deterministic seed too so that every sampler run is reproducible.
//! - `server.py` generation loop (around the `if t in self.stop_ids:` check):
//!   a stop token ends the reply immediately and is not passed to the
//!   detokenizer or parser.
//! - `server_parts/core.py::stop_strings` / `StopMatcher`: empty stop strings
//!   are dropped, OpenAI `stop` accepts at most 4 strings, and text that could
//!   be the start of a stop string is held back so a stop split across tokens
//!   or chunks is still found. [`StopStringMatcher`] is the text-level port;
//!   [`Sampler`] operates on logits and handles token-id stops.
//!
//! Sampling pipeline implemented here:
//! 1. validate logits (`NaN` and `+inf` are typed errors, `-inf` is a mask);
//! 2. apply repetition, frequency and presence penalties over the recent
//!    generated-token window;
//! 3. greedy (`temperature == 0`) picks the argmax, ties to the lowest id;
//! 4. otherwise scale by temperature, sort by logit (ties to lowest id), apply
//!    top-k, top-p (keep the first token that crosses the nucleus threshold)
//!    and min-p (keep `p >= min_p * max_p`), renormalizing after each cut;
//! 5. draw one token from the resulting categorical distribution.
//!
//! Randomness is a local SplitMix64 generator seeded from `SamplerConfig::seed`
//! (no `rand` dependency, no clock or OS entropy), so equal seeds, configs,
//! logits and token history produce identical outputs.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt;

use serde::{Deserialize, Serialize};

/// Default penalty window when a penalty is active, matching the reference
/// `penalty_last_n=64` fallback.
pub const DEFAULT_PENALTY_LAST_N: usize = 64;

/// The reference sampled engine path keeps at most this many top-k candidates.
pub const MAX_TOP_K: usize = 64;

/// OpenAI's `stop` list limit (`OPENAI_MAX_STOP` in the reference server core).
pub const MAX_OPENAI_STOP_STRINGS: usize = 4;

/// Configuration for [`Sampler`]. Field names follow the engine-side sampling
/// keys the reference forwards (`server.py::sampling_keys`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplerConfig {
    /// `0.0` is greedy; values above zero sample at that temperature.
    pub temperature: f32,
    /// Nucleus threshold in `(0.0, 1.0]`; `1.0` disables top-p filtering.
    pub top_p: f32,
    /// Keep the `top_k` highest-logit tokens; `0` disables the cut, values
    /// above [`MAX_TOP_K`] are clamped to [`MAX_TOP_K`].
    pub top_k: usize,
    /// Minimum token probability relative to the most likely token, in
    /// `[0.0, 1.0]`; `0.0` disables min-p filtering.
    pub min_p: f32,
    /// `repetition_penalty`; `1.0` is neutral. Divides positive logits and
    /// multiplies non-positive logits of tokens in the penalty window.
    pub penalty_repeat: f32,
    /// `frequency_penalty`; `0.0` is neutral. Subtracts
    /// `penalty_freq * occurrences` for tokens in the penalty window.
    pub penalty_freq: f32,
    /// `presence_penalty`; `0.0` is neutral. Subtracts `penalty_present` once
    /// for each token present in the penalty window.
    pub penalty_present: f32,
    /// Number of most recent generated tokens the penalties look at. `0`
    /// falls back to [`DEFAULT_PENALTY_LAST_N`], matching the reference server,
    /// which substitutes 64 when the value is absent or non-positive.
    pub penalty_last_n: usize,
    /// PRNG seed; `0` is deterministic in this port.
    pub seed: u64,
    /// Token ids that end generation. A stopped token is returned but not
    /// appended to the penalty history.
    pub stop_token_ids: Vec<u32>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            penalty_repeat: 1.0,
            penalty_freq: 0.0,
            penalty_present: 0.0,
            penalty_last_n: DEFAULT_PENALTY_LAST_N,
            seed: 0,
            stop_token_ids: Vec::new(),
        }
    }
}

impl SamplerConfig {
    /// Validate every numeric sampling key. Non-finite values are rejected so
    /// a bad request fails before any token is drawn.
    pub fn validate(&self) -> Result<(), SamplerError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SamplerError::InvalidConfig {
                field: "temperature",
                message: "must be finite and >= 0.0".to_string(),
            });
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(SamplerError::InvalidConfig {
                field: "top_p",
                message: "must be finite and in (0.0, 1.0]".to_string(),
            });
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(SamplerError::InvalidConfig {
                field: "min_p",
                message: "must be finite and in [0.0, 1.0]".to_string(),
            });
        }
        if !self.penalty_repeat.is_finite() || self.penalty_repeat <= 0.0 {
            return Err(SamplerError::InvalidConfig {
                field: "penalty_repeat",
                message: "must be finite and > 0.0".to_string(),
            });
        }
        if !self.penalty_freq.is_finite() {
            return Err(SamplerError::InvalidConfig {
                field: "penalty_freq",
                message: "must be finite".to_string(),
            });
        }
        if !self.penalty_present.is_finite() {
            return Err(SamplerError::InvalidConfig {
                field: "penalty_present",
                message: "must be finite".to_string(),
            });
        }
        Ok(())
    }

    /// Effective top-k cut after the reference 64-candidate clamp. `0` means no cut.
    pub fn effective_top_k(&self) -> usize {
        if self.top_k == 0 {
            0
        } else {
            self.top_k.min(MAX_TOP_K)
        }
    }

    /// Effective penalty window; `0` falls back to the reference default of 64.
    pub fn effective_penalty_last_n(&self) -> usize {
        if self.penalty_last_n == 0 {
            DEFAULT_PENALTY_LAST_N
        } else {
            self.penalty_last_n
        }
    }
}

/// Typed failures from configuration validation, logits, or stop strings.
#[derive(Debug, Clone, PartialEq)]
pub enum SamplerError {
    /// A sampling key is outside its valid domain.
    InvalidConfig {
        /// The offending config field name.
        field: &'static str,
        /// Human-readable constraint.
        message: String,
    },
    /// The logits slice was empty.
    EmptyLogits,
    /// A logit was `NaN` or `+inf`; `-inf` is allowed as a masked token.
    NonFiniteLogit {
        /// Index of the offending logit.
        index: usize,
    },
    /// Applying penalties turned a finite logit into a non-finite value.
    PenaltyOverflow {
        /// Token index whose penalized logit overflowed.
        index: usize,
    },
    /// No candidate has a finite logit (the slice was all `-inf`).
    EmptyCandidates,
    /// Token index does not fit in the `u32` token id type.
    TokenIdOverflow {
        /// Index in the logits slice.
        index: usize,
    },
    /// More OpenAI `stop` strings were provided than the API allows.
    TooManyStopStrings {
        /// Number supplied (including empty strings, as the reference counts them).
        count: usize,
        /// Maximum accepted.
        max: usize,
    },
}

impl fmt::Display for SamplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SamplerError::InvalidConfig { field, message } => {
                write!(f, "invalid sampler config `{field}`: {message}")
            }
            SamplerError::EmptyLogits => f.write_str("logits slice is empty"),
            SamplerError::NonFiniteLogit { index } => {
                write!(f, "logit at index {index} is NaN or +inf")
            }
            SamplerError::PenaltyOverflow { index } => {
                write!(f, "penalty arithmetic overflowed at logit index {index}")
            }
            SamplerError::EmptyCandidates => f.write_str("no finite logit candidates remain"),
            SamplerError::TokenIdOverflow { index } => {
                write!(f, "logit index {index} does not fit in a u32 token id")
            }
            SamplerError::TooManyStopStrings { count, max } => {
                write!(f, "stop takes at most {max} strings, got {count}")
            }
        }
    }
}

impl std::error::Error for SamplerError {}

/// Why generation ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// The drawn token id is in `stop_token_ids`.
    StopToken,
    /// A text-level stop string matched (produced by [`StopStringMatcher`],
    /// not by [`Sampler::step`]).
    StopString {
        /// The stop string that matched.
        matched: String,
    },
}

/// Result of one sampling step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleOutcome {
    /// A normal token; it has been appended to the penalty history.
    Token(u32),
    /// Generation ends here. The token is reported but not appended to the
    /// penalty history, mirroring the reference loop which breaks before the token
    /// reaches the detokenizer or parser.
    Stopped {
        /// The drawn token id.
        token_id: u32,
        /// Why generation stopped.
        reason: StopReason,
    },
}

impl SampleOutcome {
    /// The drawn token id, whether or not it is a stop token.
    pub fn token_id(&self) -> u32 {
        match self {
            SampleOutcome::Token(id) | SampleOutcome::Stopped { token_id: id, .. } => *id,
        }
    }

    /// Whether this step ended generation.
    pub fn is_stopped(&self) -> bool {
        matches!(self, SampleOutcome::Stopped { .. })
    }
}

/// SplitMix64: a small, fully deterministic PRNG with a 64-bit state.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)` from the top 53 bits.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// A stateful sampler: deterministic PRNG, token-id stop set, and the recent
/// token window used by the penalties.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    rng: SplitMix64,
    history: VecDeque<u32>,
    stop_ids: BTreeSet<u32>,
}

impl Sampler {
    /// Build a sampler from a validated config.
    pub fn new(config: SamplerConfig) -> Result<Self, SamplerError> {
        config.validate()?;
        let rng = SplitMix64::new(config.seed);
        let stop_ids = config.stop_token_ids.iter().copied().collect();
        Ok(Self {
            config,
            rng,
            history: VecDeque::new(),
            stop_ids,
        })
    }

    /// The active configuration.
    pub fn config(&self) -> &SamplerConfig {
        &self.config
    }

    /// Restore the configured seed and clear the penalty history.
    pub fn reset(&mut self) {
        self.rng = SplitMix64::new(self.config.seed);
        self.history.clear();
    }

    /// Change the seed and restart the PRNG; the penalty history is kept.
    pub fn reseed(&mut self, seed: u64) {
        self.config.seed = seed;
        self.rng = SplitMix64::new(seed);
    }

    /// Seed the penalty history with previously generated (or prompt) tokens.
    /// Only the most recent `effective_penalty_last_n()` tokens are kept.
    pub fn set_history(&mut self, tokens: &[u32]) {
        self.history.clear();
        for &token in tokens {
            self.record(token);
        }
    }

    /// Snapshot of the penalty window, oldest first.
    pub fn history(&self) -> Vec<u32> {
        self.history.iter().copied().collect()
    }

    /// Whether `token_id` is configured as a stop token.
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_ids.contains(&token_id)
    }

    /// Pure argmax over finite logits: highest logit wins, ties go to the
    /// lowest token id. `NaN` and `+inf` are errors; `-inf` entries are masked.
    pub fn argmax(logits: &[f32]) -> Result<u32, SamplerError> {
        validate_logits(logits)?;
        let mut best: Option<(usize, f32)> = None;
        for (index, &logit) in logits.iter().enumerate() {
            if !logit.is_finite() {
                continue;
            }
            match best {
                Some((_, best_logit)) if logit <= best_logit => {}
                _ => best = Some((index, logit)),
            }
        }
        let (index, _) = best.ok_or(SamplerError::EmptyCandidates)?;
        u32::try_from(index).map_err(|_| SamplerError::TokenIdOverflow { index })
    }

    /// Copy `logits` and apply the configured penalties using the current
    /// token window. Does not touch the PRNG or history.
    pub fn apply_penalties(&self, logits: &[f32]) -> Result<Vec<f32>, SamplerError> {
        validate_logits(logits)?;
        let mut out = logits.to_vec();
        if self.history.is_empty() {
            return Ok(out);
        }
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for &token in &self.history {
            *counts.entry(token).or_insert(0) += 1;
        }
        for (&token, &count) in &counts {
            let Ok(index) = usize::try_from(token) else {
                continue;
            };
            if index >= out.len() {
                continue;
            }
            let original = out[index];
            let mut logit = original;
            if self.config.penalty_repeat != 1.0 {
                logit = if logit > 0.0 {
                    logit / self.config.penalty_repeat
                } else {
                    logit * self.config.penalty_repeat
                };
            }
            if self.config.penalty_freq != 0.0 {
                logit -= self.config.penalty_freq * count as f32;
            }
            if self.config.penalty_present != 0.0 {
                logit -= self.config.penalty_present;
            }
            if original.is_finite() && !logit.is_finite() {
                return Err(SamplerError::PenaltyOverflow { index });
            }
            out[index] = logit;
        }
        Ok(out)
    }

    /// The sampling distribution after penalties, temperature, top-k, top-p
    /// and min-p: `(token_id, probability)` sorted by decreasing probability,
    /// ties by increasing token id. With `temperature == 0` this is a one-hot
    /// distribution at the greedy argmax. Does not advance the PRNG or history.
    pub fn probabilities(&self, logits: &[f32]) -> Result<Vec<(u32, f64)>, SamplerError> {
        let penalized = self.apply_penalties(logits)?;
        if self.config.temperature == 0.0 {
            let id = Self::argmax(&penalized)?;
            return Ok(vec![(id, 1.0)]);
        }

        let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(penalized.len());
        for (index, &logit) in penalized.iter().enumerate() {
            if !logit.is_finite() {
                // -inf (masked); finite values were validated above.
                continue;
            }
            let id = u32::try_from(index).map_err(|_| SamplerError::TokenIdOverflow { index })?;
            candidates.push((id, logit as f64));
        }
        if candidates.is_empty() {
            return Err(SamplerError::EmptyCandidates);
        }

        let max_logit = candidates
            .iter()
            .map(|(_, logit)| *logit)
            .fold(f64::NEG_INFINITY, f64::max);
        let inverse_temperature = 1.0 / f64::from(self.config.temperature);
        let mut total = 0.0;
        for (_, weight) in &mut candidates {
            *weight = ((*weight - max_logit) * inverse_temperature).exp();
            total += *weight;
        }
        for (_, probability) in &mut candidates {
            *probability /= total;
        }

        // Warmest temperature values are now probabilities; sort descending
        // with a deterministic lowest-id tie break.
        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });

        let top_k = self.config.effective_top_k();
        if top_k > 0 && candidates.len() > top_k {
            candidates.truncate(top_k);
            normalize(&mut candidates);
        }

        let top_p = f64::from(self.config.top_p);
        if top_p < 1.0 {
            let mut cumulative = 0.0;
            let mut keep = candidates.len();
            for (index, (_, probability)) in candidates.iter().enumerate() {
                cumulative += *probability;
                if cumulative >= top_p {
                    keep = index + 1;
                    break;
                }
            }
            candidates.truncate(keep);
            normalize(&mut candidates);
        }

        let min_p = f64::from(self.config.min_p);
        if min_p > 0.0 {
            let threshold = min_p * candidates[0].1;
            candidates.retain(|(_, probability)| *probability >= threshold);
            normalize(&mut candidates);
        }

        Ok(candidates)
    }

    /// Run one sampling step: penalties, filters, draw, then stop-token check.
    /// With `temperature == 0` this is greedy and consumes no PRNG state.
    pub fn step(&mut self, logits: &[f32]) -> Result<SampleOutcome, SamplerError> {
        if self.config.temperature == 0.0 {
            return self.greedy(logits);
        }
        let distribution = self.probabilities(logits)?;
        let total: f64 = distribution
            .iter()
            .map(|(_, probability)| *probability)
            .sum();
        let draw = self.rng.next_f64() * total;
        let mut cumulative = 0.0;
        let mut token_id = distribution
            .last()
            .map(|(id, _)| *id)
            .ok_or(SamplerError::EmptyCandidates)?;
        for (id, probability) in &distribution {
            cumulative += *probability;
            if draw < cumulative {
                token_id = *id;
                break;
            }
        }
        Ok(self.finish(token_id))
    }

    /// Greedy decoding regardless of `temperature`: argmax over the penalized
    /// logits, ties to the lowest token id. Consumes no PRNG state and still
    /// honors `stop_token_ids`.
    pub fn greedy(&mut self, logits: &[f32]) -> Result<SampleOutcome, SamplerError> {
        let penalized = self.apply_penalties(logits)?;
        let token_id = Self::argmax(&penalized)?;
        Ok(self.finish(token_id))
    }

    fn finish(&mut self, token_id: u32) -> SampleOutcome {
        if self.stop_ids.contains(&token_id) {
            SampleOutcome::Stopped {
                token_id,
                reason: StopReason::StopToken,
            }
        } else {
            self.record(token_id);
            SampleOutcome::Token(token_id)
        }
    }

    fn record(&mut self, token_id: u32) {
        self.history.push_back(token_id);
        let window = self.config.effective_penalty_last_n();
        while self.history.len() > window {
            self.history.pop_front();
        }
    }
}

fn validate_logits(logits: &[f32]) -> Result<(), SamplerError> {
    if logits.is_empty() {
        return Err(SamplerError::EmptyLogits);
    }
    for (index, &logit) in logits.iter().enumerate() {
        if logit.is_nan() || logit == f32::INFINITY {
            return Err(SamplerError::NonFiniteLogit { index });
        }
    }
    Ok(())
}

fn normalize(candidates: &mut [(u32, f64)]) {
    let total: f64 = candidates.iter().map(|(_, probability)| *probability).sum();
    if total > 0.0 && total.is_finite() {
        for (_, probability) in candidates {
            *probability /= total;
        }
    }
}

/// Text-level stop matching, ported from the reference `StopMatcher`.
///
/// Feed detokenized content with [`push`](Self::push); the returned text is
/// the part that is safe to emit. A tail that could still become a stop string
/// is held back (and returned by [`flush`](Self::flush) when generation ends
/// without a match). After a match, [`hit`](Self::hit) reports the stop string
/// and further `push` calls return nothing. The reference calls `flush` at segment
/// boundaries (tool call / thinking) because a stop string does not run across
/// them; callers here should do the same.
#[derive(Debug, Clone)]
pub struct StopStringMatcher {
    stops: Vec<String>,
    held: String,
    hit: Option<String>,
}

impl StopStringMatcher {
    /// Build a matcher, dropping empty stop strings like the reference's
    /// `stop_strings` helper. Order is preserved and decides ties at the same
    /// first-match position.
    pub fn new<S: AsRef<str>>(stops: &[S]) -> Self {
        let stops = stops
            .iter()
            .map(|stop| stop.as_ref().to_string())
            .filter(|stop| !stop.is_empty())
            .collect();
        Self {
            stops,
            held: String::new(),
            hit: None,
        }
    }

    /// OpenAI `stop` semantics: at most four strings, counted before empties
    /// are dropped, matching the reference `stop_strings`.
    pub fn from_openai<S: AsRef<str>>(stops: &[S]) -> Result<Self, SamplerError> {
        if stops.len() > MAX_OPENAI_STOP_STRINGS {
            return Err(SamplerError::TooManyStopStrings {
                count: stops.len(),
                max: MAX_OPENAI_STOP_STRINGS,
            });
        }
        Ok(Self::new(stops))
    }

    /// Anthropic `stop_sequences` semantics: any number of strings, empties
    /// dropped.
    pub fn from_anthropic<S: AsRef<str>>(stops: &[S]) -> Self {
        Self::new(stops)
    }

    /// The normalized stop list (empties already removed).
    pub fn stops(&self) -> &[String] {
        &self.stops
    }

    /// Feed a text chunk and return the text safe to emit now. Once a stop
    /// string has matched this always returns an empty string.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let buf = format!("{}{}", self.held, text);

        // Earliest match wins; equal positions keep the earlier-listed stop.
        let mut found: Option<(usize, String)> = None;
        for stop in &self.stops {
            if let Some(position) = buf.find(stop.as_str()) {
                if found
                    .as_ref()
                    .is_none_or(|(best_position, _)| position < *best_position)
                {
                    found = Some((position, stop.clone()));
                }
            }
        }
        if let Some((position, stop)) = found {
            self.held.clear();
            self.hit = Some(stop);
            return buf[..position].to_string();
        }

        // Hold the longest suffix that is a proper prefix of a stop string.
        // Compare by chars so non-ASCII stop strings slice on valid boundaries.
        let buf_chars: Vec<char> = buf.chars().collect();
        let mut keep = 0usize;
        for stop in &self.stops {
            let stop_chars: Vec<char> = stop.chars().collect();
            let limit = stop_chars.len().saturating_sub(1).min(buf_chars.len());
            for length in ((keep + 1)..=limit).rev() {
                if buf_chars[buf_chars.len() - length..] == stop_chars[..length] {
                    keep = length;
                    break;
                }
            }
        }
        if keep == 0 {
            self.held.clear();
            return buf;
        }
        let cut_chars = buf_chars.len() - keep;
        let cut_byte = buf
            .char_indices()
            .nth(cut_chars)
            .map(|(byte, _)| byte)
            .unwrap_or(buf.len());
        let held = buf[cut_byte..].to_string();
        let safe = buf[..cut_byte].to_string();
        self.held = held;
        safe
    }

    /// Release held-back text (call when generation ends without a match, or
    /// at a segment boundary where a stop string cannot continue).
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// The stop string that matched, if any.
    pub fn hit(&self) -> Option<&str> {
        self.hit.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(config: SamplerConfig) -> Sampler {
        Sampler::new(config).expect("valid test config")
    }

    fn sampled(config: SamplerConfig, logits: &[f32], steps: usize) -> Vec<u32> {
        let mut sampler = sampler(config);
        let mut out = Vec::new();
        for _ in 0..steps {
            out.push(sampler.step(logits).expect("step succeeds").token_id());
        }
        out
    }

    #[test]
    fn default_config_is_greedy_and_valid() {
        let config = SamplerConfig::default();
        config.validate().unwrap();
        assert_eq!(config.temperature, 0.0);
        assert_eq!(config.effective_top_k(), 0);
        assert_eq!(config.effective_penalty_last_n(), 64);
    }

    #[test]
    fn greedy_picks_argmax_and_ties_to_lowest_id() {
        assert_eq!(Sampler::argmax(&[0.1, 2.0, 0.5]).unwrap(), 1);
        assert_eq!(Sampler::argmax(&[1.0, 1.0, 1.0]).unwrap(), 0);
        assert_eq!(Sampler::argmax(&[-2.0, -2.0, -3.0]).unwrap(), 0);
        let outcome = sampler(SamplerConfig::default())
            .step(&[0.1, 2.0, 0.5])
            .unwrap();
        assert_eq!(outcome, SampleOutcome::Token(1));
    }

    #[test]
    fn zero_temperature_ignores_filters() {
        let config = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 0.1,
            min_p: 0.9,
            seed: 7,
            ..SamplerConfig::default()
        };
        let mut a = sampler(config);
        let logits = [0.2, 3.0, 1.0];
        let first = a.step(&logits).unwrap();
        let distribution = a.probabilities(&logits).unwrap();
        // Greedy picks the global argmax even though top_k=1 + top_p=0.1
        // would otherwise cut to token 1 anyway; min_p=0.9 would also cut.
        assert_eq!(first, SampleOutcome::Token(1));
        assert_eq!(distribution, vec![(1, 1.0)]);
    }

    #[test]
    fn empty_logits_is_typed_error() {
        let mut s = sampler(SamplerConfig {
            temperature: 1.0,
            ..SamplerConfig::default()
        });
        assert_eq!(s.step(&[]), Err(SamplerError::EmptyLogits));
        assert_eq!(Sampler::argmax(&[]), Err(SamplerError::EmptyLogits));
        assert_eq!(s.probabilities(&[]), Err(SamplerError::EmptyLogits));
    }

    #[test]
    fn all_masked_logits_is_empty_candidates() {
        let mut s = sampler(SamplerConfig {
            temperature: 1.0,
            ..SamplerConfig::default()
        });
        let logits = [f32::NEG_INFINITY, f32::NEG_INFINITY];
        assert_eq!(s.step(&logits), Err(SamplerError::EmptyCandidates));
        assert_eq!(
            Sampler::greedy(&mut s, &logits),
            Err(SamplerError::EmptyCandidates)
        );
        assert_eq!(s.probabilities(&logits), Err(SamplerError::EmptyCandidates));
    }

    #[test]
    fn non_finite_logits_are_typed_errors() {
        let mut s = sampler(SamplerConfig::default());
        assert_eq!(
            s.step(&[1.0, f32::NAN, 0.0]),
            Err(SamplerError::NonFiniteLogit { index: 1 })
        );
        assert_eq!(
            s.step(&[1.0, f32::INFINITY, 0.0]),
            Err(SamplerError::NonFiniteLogit { index: 1 })
        );
        // -inf is a valid mask, not an error.
        assert_eq!(Sampler::argmax(&[f32::NEG_INFINITY, 0.5]).unwrap(), 1);
    }

    #[test]
    fn zero_logits_are_uniform_and_greedy_is_token_zero() {
        let logits = [0.0, 0.0, 0.0, 0.0];
        let greedy = sampler(SamplerConfig::default());
        let mut greedy = greedy;
        assert_eq!(greedy.step(&logits).unwrap(), SampleOutcome::Token(0));

        let s = sampler(SamplerConfig {
            temperature: 1.0,
            ..SamplerConfig::default()
        });
        let distribution = s.probabilities(&logits).unwrap();
        assert_eq!(distribution.len(), 4);
        for (_, probability) in &distribution {
            assert!((probability - 0.25).abs() < 1e-12);
        }
        assert!((distribution.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn top_k_keeps_only_highest_logits() {
        let s = sampler(SamplerConfig {
            temperature: 1.0,
            top_k: 2,
            ..SamplerConfig::default()
        });
        let distribution = s.probabilities(&[0.1, 3.0, 2.0, -1.0]).unwrap();
        assert_eq!(distribution.len(), 2);
        assert_eq!(distribution[0].0, 1);
        assert_eq!(distribution[1].0, 2);
        assert!((distribution[0].1 + distribution[1].1 - 1.0).abs() < 1e-12);
        assert!(distribution[0].1 > distribution[1].1);
    }

    #[test]
    fn top_k_is_clamped_to_64_candidates() {
        let logits: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let s = sampler(SamplerConfig {
            temperature: 1.0,
            top_k: 1000,
            ..SamplerConfig::default()
        });
        assert_eq!(s.config().effective_top_k(), MAX_TOP_K);
        let distribution = s.probabilities(&logits).unwrap();
        assert_eq!(distribution.len(), MAX_TOP_K);
        assert_eq!(distribution[0].0, 99);
    }

    #[test]
    fn top_p_keeps_through_the_nucleus_crossing_token() {
        let s = sampler(SamplerConfig {
            temperature: 1.0,
            top_p: 0.6,
            ..SamplerConfig::default()
        });
        // softmax probabilities are exactly .5, .3, .2.
        let logits = [0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];
        let distribution = s.probabilities(&logits).unwrap();
        assert_eq!(distribution.len(), 2);
        assert_eq!(distribution[0].0, 0);
        assert_eq!(distribution[1].0, 1);
        assert!((distribution[0].1 - 0.625).abs() < 1e-5);
        assert!((distribution[1].1 - 0.375).abs() < 1e-5);
    }

    #[test]
    fn min_p_keeps_tokens_above_relative_threshold() {
        let s = sampler(SamplerConfig {
            temperature: 1.0,
            min_p: 0.59,
            ..SamplerConfig::default()
        });
        // probabilities .5, .3, .2; threshold = .59 * .5 = .295
        let logits = [0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln()];
        let distribution = s.probabilities(&logits).unwrap();
        assert_eq!(
            distribution.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert!((distribution.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn filters_chain_top_k_then_top_p_then_min_p() {
        let s = sampler(SamplerConfig {
            temperature: 1.0,
            top_k: 3,
            top_p: 0.8,
            min_p: 0.5,
            ..SamplerConfig::default()
        });
        // top-3 probabilities: .5, .3, .2 (after renormalizing from 4th
        // token's tiny mass the ordering and approximate ratios hold).
        let logits = [0.5_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln(), -20.0];
        let distribution = s.probabilities(&logits).unwrap();
        // top_k -> {0,1,2}; top_p .8 -> {0,1} (.5+.3 >= .8 approx);
        // min_p .5 -> threshold .5 * .625 = .3125 keeps {0,1}.
        assert_eq!(
            distribution.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    #[test]
    fn penalties_apply_only_within_last_n_window() {
        let s = sampler(SamplerConfig {
            penalty_repeat: 1.0,
            penalty_freq: 1.0,
            penalty_present: 0.5,
            penalty_last_n: 2,
            ..SamplerConfig::default()
        });
        let mut s = s;
        s.set_history(&[0, 0, 1, 0]);
        assert_eq!(s.history(), vec![1, 0]);
        let penalized = s.apply_penalties(&[5.0, 5.0, 5.0]).unwrap();
        // token 0 occurs once, token 1 once in the window.
        assert!((penalized[0] - (5.0 - 1.0 - 0.5)).abs() < 1e-6);
        assert!((penalized[1] - (5.0 - 1.0 - 0.5)).abs() < 1e-6);
        assert_eq!(penalized[2], 5.0);
    }

    #[test]
    fn frequency_penalty_scales_with_occurrences() {
        let mut s = sampler(SamplerConfig {
            penalty_freq: 0.5,
            penalty_last_n: 16,
            ..SamplerConfig::default()
        });
        s.set_history(&[0, 0, 1]);
        let penalized = s.apply_penalties(&[2.0, 1.0]).unwrap();
        assert!((penalized[0] - 1.0).abs() < 1e-6); // 2.0 - .5*2
        assert!((penalized[1] - 0.5).abs() < 1e-6); // 1.0 - .5*1
    }

    #[test]
    fn presence_penalty_is_flat_per_token() {
        let mut s = sampler(SamplerConfig {
            penalty_present: 3.0,
            penalty_last_n: 16,
            ..SamplerConfig::default()
        });
        s.set_history(&[0]);
        let step = s.step(&[2.0, 1.0]).unwrap();
        assert_eq!(step, SampleOutcome::Token(1));
    }

    #[test]
    fn repetition_penalty_scales_positive_and_negative_logits() {
        let mut s = sampler(SamplerConfig {
            penalty_repeat: 2.0,
            penalty_last_n: 16,
            ..SamplerConfig::default()
        });
        s.set_history(&[0, 2]);
        let penalized = s.apply_penalties(&[4.0, 3.0, -2.0, -3.0]).unwrap();
        assert!((penalized[0] - 2.0).abs() < 1e-6);
        assert_eq!(penalized[1], 3.0);
        assert!((penalized[2] - -4.0).abs() < 1e-6);
        assert_eq!(penalized[3], -3.0);
        assert_eq!(s.step(&[4.0, 3.0]).unwrap(), SampleOutcome::Token(1));
    }

    #[test]
    fn penalty_token_missing_from_logits_is_ignored() {
        let mut s = sampler(SamplerConfig {
            penalty_present: 1.0,
            ..SamplerConfig::default()
        });
        s.set_history(&[99]);
        let penalized = s.apply_penalties(&[1.0, 2.0]).unwrap();
        assert_eq!(penalized, vec![1.0, 2.0]);
    }

    #[test]
    fn penalty_last_n_zero_falls_back_to_64() {
        let mut s = sampler(SamplerConfig {
            penalty_present: 10.0,
            penalty_last_n: 0,
            ..SamplerConfig::default()
        });
        let history: Vec<u32> = (0..70).map(|i| i % 2).collect();
        s.set_history(&history);
        assert_eq!(s.history().len(), 64);
        assert_eq!(s.config().effective_penalty_last_n(), 64);
    }

    #[test]
    fn seed_reproducibility_and_history_independence() {
        let config = SamplerConfig {
            temperature: 1.0,
            seed: 42,
            ..SamplerConfig::default()
        };
        let logits = [0.0, 0.0, 0.0, 0.0];
        let first = sampled(config.clone(), &logits, 32);
        let second = sampled(config.clone(), &logits, 32);
        assert_eq!(first, second);

        // reset() restores seed + empty history, so the output repeats.
        let mut s = sampler(config.clone());
        let mut sequence = Vec::new();
        for _ in 0..32 {
            sequence.push(s.step(&logits).unwrap().token_id());
        }
        assert_eq!(sequence, first);
        s.reset();
        let mut repeated = Vec::new();
        for _ in 0..32 {
            repeated.push(s.step(&logits).unwrap().token_id());
        }
        assert_eq!(repeated, first);
    }

    #[test]
    fn config_parses_reference_bitinf_keys_with_defaults() {
        let config: SamplerConfig = serde_json::from_str(
            r#"{
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "penalty_repeat": 1.1,
                "penalty_freq": 0.2,
                "penalty_present": 0.3,
                "penalty_last_n": 32,
                "seed": 123
            }"#,
        )
        .unwrap();
        assert_eq!(config.temperature, 0.7);
        assert_eq!(config.top_p, 0.9);
        assert_eq!(config.top_k, 40);
        assert_eq!(config.min_p, 0.05);
        assert_eq!(config.penalty_repeat, 1.1);
        assert_eq!(config.penalty_freq, 0.2);
        assert_eq!(config.penalty_present, 0.3);
        assert_eq!(config.penalty_last_n, 32);
        assert_eq!(config.seed, 123);
        assert!(config.stop_token_ids.is_empty());

        let defaults: SamplerConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(defaults, SamplerConfig::default());
        let round_trip: SamplerConfig =
            serde_json::from_str(&serde_json::to_string(&defaults).unwrap()).unwrap();
        assert_eq!(round_trip, defaults);
    }

    #[test]
    fn reseed_changes_stream_and_reset_returns_to_new_seed() {
        let logits = [0.0, 0.0, 0.0, 0.0];
        let mut s = sampler(SamplerConfig {
            temperature: 1.0,
            seed: 1,
            ..SamplerConfig::default()
        });
        let before: Vec<u32> = (0..16)
            .map(|_| s.step(&logits).unwrap().token_id())
            .collect();
        s.reseed(2);
        assert_eq!(s.config().seed, 2);
        s.reset();
        let after: Vec<u32> = (0..16)
            .map(|_| s.step(&logits).unwrap().token_id())
            .collect();
        let fresh = sampled(
            SamplerConfig {
                temperature: 1.0,
                seed: 2,
                ..SamplerConfig::default()
            },
            &logits,
            16,
        );
        assert_eq!(after, fresh);
        assert_ne!(before, after);
    }

    #[test]
    fn different_seeds_produce_different_streams() {
        let logits = [0.0, 0.0, 0.0, 0.0];
        let a = sampled(
            SamplerConfig {
                temperature: 1.0,
                seed: 1,
                ..SamplerConfig::default()
            },
            &logits,
            32,
        );
        let b = sampled(
            SamplerConfig {
                temperature: 1.0,
                seed: 2,
                ..SamplerConfig::default()
            },
            &logits,
            32,
        );
        assert_ne!(a, b);
    }

    #[test]
    fn exact_deterministic_sample_sequence_is_pinned() {
        // SplitMix64 reference outputs for seed 0. The token stream below was
        // cross-checked against an independent Python SplitMix64 replay of
        // the same uniform draws over four equal-probability logits.
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(rng.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(rng.next_u64(), 0x06C4_5D18_8009_454F);
        let logits = [0.0, 0.0, 0.0, 0.0];
        let sequence = sampled(
            SamplerConfig {
                temperature: 1.0,
                seed: 42,
                ..SamplerConfig::default()
            },
            &logits,
            8,
        );
        assert_eq!(sequence, vec![2, 0, 1, 1, 0, 3, 0, 3]);
    }

    #[test]
    fn stop_token_ends_generation_and_is_not_recorded() {
        let mut s = sampler(SamplerConfig {
            temperature: 1.0,
            stop_token_ids: vec![2],
            ..SamplerConfig::default()
        });
        let outcome = s.step(&[0.0, 0.0, 100.0]).unwrap();
        assert_eq!(
            outcome,
            SampleOutcome::Stopped {
                token_id: 2,
                reason: StopReason::StopToken,
            }
        );
        assert!(outcome.is_stopped());
        assert_eq!(outcome.token_id(), 2);
        assert!(s.history().is_empty());
        assert!(s.is_stop_token(2));
        assert!(!s.is_stop_token(1));
    }

    #[test]
    fn greedy_honors_stop_tokens_too() {
        let mut s = sampler(SamplerConfig {
            stop_token_ids: vec![1],
            ..SamplerConfig::default()
        });
        assert_eq!(
            s.step(&[0.0, 5.0]).unwrap(),
            SampleOutcome::Stopped {
                token_id: 1,
                reason: StopReason::StopToken,
            }
        );
    }

    #[test]
    fn invalid_configs_are_typed_errors() {
        let cases: Vec<(SamplerConfig, &'static str)> = vec![
            (
                SamplerConfig {
                    temperature: f32::NAN,
                    ..SamplerConfig::default()
                },
                "temperature",
            ),
            (
                SamplerConfig {
                    temperature: -1.0,
                    ..SamplerConfig::default()
                },
                "temperature",
            ),
            (
                SamplerConfig {
                    top_p: 0.0,
                    ..SamplerConfig::default()
                },
                "top_p",
            ),
            (
                SamplerConfig {
                    top_p: 1.5,
                    ..SamplerConfig::default()
                },
                "top_p",
            ),
            (
                SamplerConfig {
                    min_p: 1.1,
                    ..SamplerConfig::default()
                },
                "min_p",
            ),
            (
                SamplerConfig {
                    min_p: f32::NAN,
                    ..SamplerConfig::default()
                },
                "min_p",
            ),
            (
                SamplerConfig {
                    penalty_repeat: 0.0,
                    ..SamplerConfig::default()
                },
                "penalty_repeat",
            ),
            (
                SamplerConfig {
                    penalty_freq: f32::INFINITY,
                    ..SamplerConfig::default()
                },
                "penalty_freq",
            ),
            (
                SamplerConfig {
                    penalty_present: f32::NAN,
                    ..SamplerConfig::default()
                },
                "penalty_present",
            ),
        ];
        for (config, field) in cases {
            match Sampler::new(config) {
                Err(SamplerError::InvalidConfig { field: got, .. }) => assert_eq!(got, field),
                other => panic!("expected InvalidConfig for {field}, got {other:?}"),
            }
        }
    }

    #[test]
    fn tiny_temperature_does_not_overflow_to_nan() {
        let s = sampler(SamplerConfig {
            temperature: 1e-30,
            ..SamplerConfig::default()
        });
        let distribution = s.probabilities(&[f32::MAX, -f32::MAX, 0.0]).unwrap();
        assert_eq!(distribution.len(), 3);
        assert_eq!(distribution[0].0, 0);
        for (_, probability) in &distribution {
            assert!(probability.is_finite());
        }
        assert!((distribution.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn stop_strings_filter_empty_and_hold_back_prefixes() {
        assert_eq!(
            StopStringMatcher::new(&["", "END", "X"]).stops(),
            &["END".to_string(), "X".to_string()]
        );
        let mut m = StopStringMatcher::new(&["<|im_end|>", "\nUser:"]);
        assert_eq!(m.push("Neraz"), "Neraz");
        assert_eq!(m.push("im<|im"), "im");
        assert_eq!(m.push("_end|>"), "");
        assert_eq!(m.hit(), Some("<|im_end|>"));
        assert_eq!(m.push("after"), "");
        assert_eq!(m.hit(), Some("<|im_end|>"));
    }

    #[test]
    fn stop_string_matches_earliest_and_flushes_without_match() {
        let mut m = StopStringMatcher::new(&["abc", "b"]);
        assert_eq!(m.push("xxa"), "xx");
        assert_eq!(m.push("bcZZ"), "");
        // "abc" starts at byte 2, "b" at byte 3: the earliest match wins.
        assert_eq!(m.hit(), Some("abc"));

        let mut no_match = StopStringMatcher::new(&["END"]);
        assert_eq!(no_match.push("hello EN"), "hello ");
        assert_eq!(no_match.flush(), "EN");
        assert_eq!(no_match.flush(), "");
        assert_eq!(no_match.hit(), None);
    }

    #[test]
    fn stop_string_tie_keeps_first_listed_stop() {
        let mut m = StopStringMatcher::new(&["ab", "a"]);
        assert_eq!(m.push("ab"), "");
        assert_eq!(m.hit(), Some("ab"));
    }

    #[test]
    fn stop_string_handles_non_ascii_boundaries() {
        let mut m = StopStringMatcher::new(&["结束语"]);
        assert_eq!(m.push("文本结"), "文本");
        assert_eq!(m.push("束语后"), "");
        assert_eq!(m.hit(), Some("结束语"));
    }

    #[test]
    fn openai_stop_limit_is_enforced() {
        let five = ["a", "b", "c", "d", "e"];
        assert_eq!(
            StopStringMatcher::from_openai(&five).unwrap_err(),
            SamplerError::TooManyStopStrings { count: 5, max: 4 }
        );
        // The reference counts before dropping empties, so five entries with two
        // empties still exceed the OpenAI limit.
        assert!(StopStringMatcher::from_openai(&["", "", "a", "b", "c"]).is_err());
        assert!(StopStringMatcher::from_openai(&["a", "b", "c", "d"]).is_ok());
        assert!(StopStringMatcher::from_anthropic(&five).hit().is_none());
    }
}
