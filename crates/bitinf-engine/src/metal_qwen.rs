//! Metal dispatch helpers for the Qwen4 QSA reference block.
//!
//! This small layer lets [`crate::qwen4_qsa`] use the existing public
//! [`MetalBackend`] GEMV and GQA attention methods while keeping the QSA module
//! free of Metal device details. A thread-local [`MetalBackend`] cache is opened
//! lazily once per thread; the helpers honor
//! [`crate::metal_backend::metal_acceleration`] (including `BITINF_METAL=off`)
//! and return `None` on disabled/unavailable/error paths so QSA can use its
//! scalar loops unchanged.
//!
//! # Supported shapes
//!
//! * Projection: `input` is row-major `[tokens, input_dim]` F32, `weight` is
//!   row-major `[output_dim, input_dim]` F32, output is `[tokens, output_dim]`.
//!   One Metal GEMV is launched per token (weights are re-uploaded per token by
//!   the public backend); the helper requires
//!   `tokens * output_dim * input_dim >= QSA_METAL_PROJECTION_MIN_MACS`.
//! * Selected-token GQA attention: `query` is `[num_heads * head_dim]` for one
//!   query token, `key`/`value` are dense gathered
//!   `[selected_tokens, num_kv_heads, head_dim]` F32, output is
//!   `[num_heads * head_dim]`. Requires `num_heads % num_kv_heads == 0` and
//!   `selected_tokens * num_heads * head_dim >= QSA_METAL_ATTENTION_MIN_MACS`.
//!
//! Quantized projection weights are not supported here: QSA receives F32
//! projection stripes and only its KV cache has quantized storage formats.
//! Q4_0 KV rotation (FWHT-256) and the gated output remain in `qwen4_qsa`; this
//! helper only performs the F32 GQA math on gathered K/V rows.
//!
//! # Diagnostics
//!
//! Thread-local counters record successful Metal projection/attention helper
//! dispatches for tests and diagnostics: [`qsa_metal_projection_dispatches`],
//! [`qsa_metal_attention_dispatches`], and [`reset_qsa_metal_counters`].
#![allow(unexpected_cfgs)]

use std::cell::{Cell, RefCell};

use crate::metal_backend::{self, MetalAcceleration, MetalBackend};

/// Minimum multiply-add count for routing QSA projections to Metal GEMV.
pub const QSA_METAL_PROJECTION_MIN_MACS: usize = 1 << 14;

/// Minimum multiply-add count (`selected_tokens * num_heads * head_dim`) for
/// routing one QSA selected-token attention query to Metal GQA.
pub const QSA_METAL_ATTENTION_MIN_MACS: usize = 1 << 15;

thread_local! {
    static QSA_METAL_BACKEND: RefCell<Option<MetalBackend>> = const { RefCell::new(None) };
    static QSA_METAL_PROJECTION_DISPATCHES: Cell<u64> = const { Cell::new(0) };
    static QSA_METAL_ATTENTION_DISPATCHES: Cell<u64> = const { Cell::new(0) };
}

/// Number of successful Metal projection helper calls on this thread since the
/// last [`reset_qsa_metal_counters`] (one per projection matrix, not per token).
pub fn qsa_metal_projection_dispatches() -> u64 {
    QSA_METAL_PROJECTION_DISPATCHES.with(Cell::get)
}

/// Number of successful Metal selected-token GQA attention calls on this thread
/// since the last [`reset_qsa_metal_counters`].
pub fn qsa_metal_attention_dispatches() -> u64 {
    QSA_METAL_ATTENTION_DISPATCHES.with(Cell::get)
}

/// Reset this thread's QSA Metal dispatch counters.
pub fn reset_qsa_metal_counters() {
    QSA_METAL_PROJECTION_DISPATCHES.with(|cell| cell.set(0));
    QSA_METAL_ATTENTION_DISPATCHES.with(|cell| cell.set(0));
}

fn with_metal_backend<T>(op: impl FnOnce(&MetalBackend) -> Option<T>) -> Option<T> {
    if metal_backend::metal_acceleration() != MetalAcceleration::Auto {
        return None;
    }
    QSA_METAL_BACKEND.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(MetalBackend::open());
        }
        let backend = slot.as_ref()?;
        if !matches!(backend, MetalBackend::Metal(_)) {
            return None;
        }
        op(backend)
    })
}

/// Try the Metal backend for one linear projection
/// `output[t] = weight * input[t]` over all `tokens` rows.
///
/// Returns `None` when shapes are invalid, the work is below
/// [`QSA_METAL_PROJECTION_MIN_MACS`], acceleration is disabled/unavailable, or
/// any token GEMV returns an error; the caller then runs its scalar projection.
pub fn project_rows(
    input: &[f32],
    tokens: usize,
    input_dim: usize,
    weight: &[f32],
    output_dim: usize,
) -> Option<Vec<f32>> {
    if tokens == 0 || input_dim == 0 || output_dim == 0 {
        return None;
    }
    let input_len = tokens.checked_mul(input_dim)?;
    let weight_len = output_dim.checked_mul(input_dim)?;
    if input.len() != input_len || weight.len() != weight_len {
        return None;
    }
    let work = tokens.checked_mul(output_dim)?.checked_mul(input_dim)?;
    if work < QSA_METAL_PROJECTION_MIN_MACS {
        return None;
    }
    let result = with_metal_backend(|backend| {
        let mut output = Vec::with_capacity(tokens.checked_mul(output_dim)?);
        for token in 0..tokens {
            let row = &input[token * input_dim..(token + 1) * input_dim];
            let projected = backend.gemv_f32(weight, output_dim, input_dim, row).ok()?;
            output.extend(projected);
        }
        Some(output)
    });
    if result.is_some() {
        QSA_METAL_PROJECTION_DISPATCHES.with(|cell| cell.set(cell.get() + 1));
    }
    result
}

/// Whether a selected-token attention query is large enough and Metal
/// acceleration is enabled for [`attention_gqa`].
pub fn attention_gqa_eligible(
    selected_tokens: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> bool {
    if selected_tokens == 0
        || num_heads == 0
        || num_kv_heads == 0
        || head_dim == 0
        || !num_heads.is_multiple_of(num_kv_heads)
    {
        return false;
    }
    let work = selected_tokens
        .checked_mul(num_heads)
        .and_then(|value| value.checked_mul(head_dim));
    work.is_some_and(|work| work >= QSA_METAL_ATTENTION_MIN_MACS)
        && metal_backend::metal_acceleration() == MetalAcceleration::Auto
}

/// Try one selected-token GQA attention query on Metal.
///
/// `query` has length `num_heads * head_dim`; `key`/`value` are dense gathered
/// tokens `[selected, num_kv_heads, head_dim]`; output is
/// `[num_heads * head_dim]`. Non-causal and scaled by `scale`, matching the
/// scalar QSA inner loop over `selection.selected_tokens`.
pub fn attention_gqa(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Option<Vec<f32>> {
    if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return None;
    }
    let kv_width = num_kv_heads.checked_mul(head_dim)?;
    let query_len = num_heads.checked_mul(head_dim)?;
    if query.len() != query_len || key.len() != value.len() || !key.len().is_multiple_of(kv_width) {
        return None;
    }
    let selected = key.len() / kv_width;
    if !attention_gqa_eligible(selected, num_heads, num_kv_heads, head_dim) {
        return None;
    }
    let result = with_metal_backend(|backend| {
        backend
            .attention_gqa_f32(
                query,
                key,
                value,
                1,
                selected,
                num_heads,
                num_kv_heads,
                head_dim,
                false,
                scale,
            )
            .ok()
    });
    if result.is_some() {
        QSA_METAL_ATTENTION_DISPATCHES.with(|cell| cell.set(cell.get() + 1));
    }
    result
}
