//! Real Apple Metal compute slice for BitInf (macOS targets only).
//!
//! The module ships a small Metal Shading Language (MSL) program as a string and
//! compiles it **at runtime** with `newLibraryWithSource` (through the `metal`
//! crate, which is a macOS-only dependency of this crate). It then builds compute
//! pipelines and dispatches them through a shared-storage command queue. No
//! offline `.metallib` is built and the `xcrun metal` compiler is not invoked at
//! build time or run time.
//!
//! # Kernels
//!
//! Inputs are dense row-major contiguous slices; results and all arithmetic are
//! F32. Calls are synchronous (each call uploads inputs, encodes one command
//! buffer, commits, waits, and reads back):
//!
//! | Rust entry point | MSL kernel | Shape contract |
//! | --- | --- | --- |
//! | [`MetalDevice::vector_add`] | `bi_vector_add` | `a.len() == b.len() > 0` |
//! | [`MetalDevice::gemv_f32`] | `bi_gemv_f32` / `bi_gemv_f32_vec4` | `matrix` is `rows x cols`, `vector.len() == cols`, dims `> 0`; `float4` loads when `cols % 4 == 0` |
//! | [`MetalDevice::matmul_f32`] | `bi_matmul_f32_tiled` / `bi_matmul_f32` | `lhs` is `rows x inner`, `rhs` is `inner x cols`, dims `> 0`; 16x16 threadgroup-tiled when the pipeline allows 256 threads |
//! | [`MetalDevice::softmax_f32`] | `bi_softmax_f32` | non-empty, every input finite |
//! | [`MetalDevice::block_dequantize_f32`] | `bi_block_dequantize_f32` | `values` length a positive multiple of `block_size`; `scales.len() == values.len() / block_size` |
//! | [`MetalDevice::block_scaled_gemv_f32`] | `bi_block_scaled_gemv_f32` | dense `rows x cols`, `cols % block_size == 0`, `scales.len() == rows * (cols / block_size)`, `vector.len() == cols` |
//! | [`MetalDevice::gemv_f16_block_scaled_f32`] | `bi_gemv_f16_block_scaled_f32` | F16 bits `rows x cols` (`u16`, little-endian) plus per-block F32 scales; same block shape rules as block-scaled GEMV |
//! | [`MetalDevice::gemv_bf16_block_scaled_f32`] | `bi_gemv_bf16_block_scaled_f32` | BF16 bits `rows x cols` (`u16`, little-endian) plus per-block F32 scales |
//! | [`MetalDevice::q8_0_gemv_f32`] | `bi_q8_0_gemv_f32` | native GGML Q8_0 34-byte blocks; `cols % 32 == 0`, `blocks.len() == rows * (cols / 32) * 34` |
//! | [`MetalDevice::q4_0_gemv_f32`] | `bi_q4_0_gemv_f32` | native GGML Q4_0 18-byte blocks; 32 elements, `cols % 32 == 0`, `blocks.len() == rows * (cols / 32) * 18` |
//! | [`MetalDevice::q4_1_gemv_f32`] | `bi_q4_1_gemv_f32` | native GGML Q4_1 20-byte blocks; 32 elements, `cols % 32 == 0`, `blocks.len() == rows * (cols / 32) * 20` |
//! | [`MetalDevice::q4_k_gemv_f32`] | `bi_q4_k_gemv_f32` | native GGML Q4_K 144-byte blocks; 256 elements, `cols % 256 == 0`, `blocks.len() == rows * (cols / 256) * 144` |
//! | [`MetalDevice::q6_k_gemv_f32`] | `bi_q6_k_gemv_f32` | native GGML Q6_K 210-byte blocks; 256 elements, `cols % 256 == 0`, `blocks.len() == rows * (cols / 256) * 210` |
//! | [`MetalDevice::silu_mul_f32`] | `bi_silu_mul_f32` | `gate.len() == up.len() > 0` |
//! | [`MetalDevice::attention_f32`] | `bi_attention_scores_softmax` then `bi_attention_weighted_sum` | `query` `[queries, head_dim]`, `key`/`value` `[keys, head_dim]`, finite inputs and scale, optional causal mask (`k > q`) |
//! | [`MetalDevice::attention_gqa_f32`] | `bi_gqa_scores_softmax` then `bi_gqa_weighted_sum` | `query` `[queries, num_heads, head_dim]`, `key`/`value` `[keys, num_kv_heads, head_dim]`, `num_heads % num_kv_heads == 0`, finite inputs/scale, optional causal mask with `queries <= keys` |
//!
//! The F32 block kernels are quantized-friendly adapters: callers supply
//! already decoded F32 block values plus one F32 scale per block, and the GPU
//! applies the scale in the dequantize or fused GEMV kernel. The F16/BF16
//! kernels are bit-exact MSL ports of `tensors::f16_to_f32` /
//! `tensors::bf16_to_f32` (including subnormals and NaN payload shifting) with
//! per-block F32 scales. The Q8_0 kernel reads the same 34-byte block layout as
//! `tensors::dequantize_block`: 2-byte little-endian F16 scale followed by 32
//! signed `i8` quants, fused with the GEMV dot product. The Q4_0 (18-byte),
//! Q4_1 (20-byte), Q4_K (144-byte) and Q6_K (210-byte) kernels decode the
//! exact block layouts and element orders of `tensors::dequantize_q4_0`,
//! `dequantize_q4_1`, `dequantize_q4_k` (including `get_scale_min_k4`) and
//! `dequantize_q6_k`, then accumulate the dot product in ascending column
//! order; CPU references call `tensors::dequantize_block` directly so layout
//! parity is exercised against the existing codec. Each of Q4_0/Q4_1/Q4_K/Q6_K/
//! Q8_0 also has a batched `*_gemm_f32` kernel (`q4_0_gemm_f32`, ...) where
//! `gid` covers `tokens * rows`: the weight blocks are uploaded once per call
//! and reused for every token, output is row-major `[tokens, rows]`, and each
//! thread serially decodes/accumulates one (token, row) output. This is a
//! token-batched fused dequantize+GEMM (not a shared-memory tiled/tensor-core
//! GEMM). Every element count, matrix row/column count, `tokens * rows`, and
//! `rows * inner` / `inner * cols` / `queries * num_heads * keys` intermediate
//! product must fit in `u32` and not overflow `usize`, because the kernels use
//! `uint` indices and scalars.
//!
//! # Integrity and numeric tolerance
//!
//! GEMV uses one GPU thread per row (vectorized with four `float4` accumulator
//! lanes when `cols % 4 == 0`, reduced as `(x + y) + (z + w)` at the end); tiled
//! matmul uses 256 threads per threadgroup with two 16x16 threadgroup-memory
//! tiles and accumulates each output in ascending `k` order; the softmax kernel
//! is one GPU thread doing max, sum-of-exp, then normalize; silu-multiply is one
//! thread per element; single-head attention is one thread per query row for
//! scores+softmax and one thread per output element for the weighted sum; GQA
//! attention generalizes that to one thread per (query, query-head) row and
//! maps query head `h` to KV head `h / (num_heads / num_kv_heads)`. F16/BF16/
//! Q8_0/Q4_0/Q4_1/Q4_K/Q6_K GEMV use one thread per row with ascending-column
//! accumulation after decoding; the quantized payloads use aligned 16-bit or
//! 32-bit loads (`Q4_0` u16 payload, `Q4_1` u32 payload, `Q4_K` u32 scales and
//! qs, `Q6_K` u16 ql/qh/scales) before nibble/bit extraction. All of this is
//! still a different F32 evaluation from the scalar CPU fallback (accumulation
//! grouping, GPU contraction/rounding, and `exp` accuracy differ), so tests
//! compare against CPU with `|gpu - cpu| <= atol + rtol * |cpu|`:
//!
//! * vector add: `atol = 1e-6`, `rtol = 0`
//! * GEMV and matmul: `atol = 1e-4`, `rtol = 1e-4`
//! * softmax: `atol = 1e-5`, `rtol = 1e-4`
//! * block dequantize: `atol = 1e-6`, `rtol = 1e-6`
//! * block-scaled / F16 / BF16 / Q8_0 / Q4_0 / Q4_1 / Q4_K / Q6_K GEMV and
//!   quantized GEMM: `atol = 1e-4`, `rtol = 1e-4`
//! * silu-multiply: `atol = 1e-5`, `rtol = 1e-4`
//! * single-head and GQA attention: `atol = 1e-4`, `rtol = 1e-4`
//!
//! The tests are compiled on every target; the GPU-parity tests are gated on
//! `target_os = "macos"` and require the host's system-default Metal device.
//!
//! # Errors, devices, and CPU fallback
//!
//! [`MetalError`] is a closed typed error enum (no stringly-typed `Box<dyn
//! Error>`). [`MetalDevice`] is the real GPU path and returns errors directly.
//! [`MetalBackend`] is the selection layer opened by [`MetalBackend::open`]:
//! it tries the system-default Metal device and, if opening or runtime compilation
//! fails, stores the typed reason and runs every operation on the scalar CPU
//! implementation. The `*_with_fallback` methods go one step further and, if a
//! Metal dispatch itself fails (for example a command-buffer error or a buffer
//! larger than `maxBufferLength`), rerun that operation on the CPU and report the
//! path and reason in [`FallbackResult`]. Shape and input validation happens
//! before either path, so invalid input is always a typed error and never
//! silently falls back.
//!
//! On non-macOS targets the `metal` dependency is absent: [`MetalDevice::new`]
//! returns [`MetalError::Unavailable`], and [`MetalBackend::open`] selects the CPU
//! with that reason. Metal is the only GPU runtime implemented or claimed here;
//! this file does not claim CUDA, HIP, or SYCL kernels.
//!
//! # Unsupported shapes and operations (gaps)
//!
//! * Native fused dequantize+GEMV exists for Q8_0, Q4_0, Q4_1, Q4_K, and Q6_K;
//!   Q5_0/Q5_1, Q2_K/Q3_K/Q5_K, IQ types, Q2_0, Q8_K/MXFP4, and standalone
//!   dequantize or quantized matmul kernels are not implemented. F16/BF16 GEMV
//!   inputs are 16-bit bit slices plus F32 block scales; F32-only tensors,
//!   F64, and integer compute are not supported.
//! * No strided, transposed, or non-contiguous views, and no batched/broadcast
//!   matmul; inputs are dense contiguous slices with explicit dimensions.
//! * Empty inputs and zero-sized matrix dimensions are rejected with
//!   [`MetalError::Shape`]; softmax and attention reject non-finite values with
//!   [`MetalError::NonFiniteInput`]; attention also rejects a non-finite scale
//!   with [`MetalError::InvalidArgument`].
//! * Anything whose dimensions or element counts exceed `u32::MAX` is rejected
//!   (the MSL kernels use `uint` indices/scalars).
//! * Single-head and GQA attention produce full dense outputs with only an
//!   optional causal mask; GQA accepts token-major `[keys, num_kv_heads,
//!   head_dim]` K/V slices suitable for a KV cache, but no cache append logic,
//!   paged cache, sliding-window/ALiBi masks, dropout, or fused QK-softmax-V
//!   kernel. [`crate::forward::Attention::forward_step`] routes large cached
//!   decode steps through this kernel via `metal_forward_gqa_attention` with
//!   CPU fallback; other attention callers use the `MetalDevice` /
//!   [`MetalBackend`] methods directly.
//! * No RMSNorm, RoPE, fused MLP, in-place operations, or tensor-layout
//!   conversion kernels. The crate's `gpu` module, which still reports Metal as a
//!   probe stub, is intentionally not modified by this slice; wiring
//!   [`MetalBackend`] into that reporting path is follow-up work.
//!
//! # Performance gaps
//!
//! These remain correctness-first kernels, not tuned inference kernels: GEMV
//! assigns one thread per row with `float4` loads but no cross-thread reduction
//! when a row is long; matmul uses a 16x16 threadgroup tile and threadgroup
//! memory but scalar loads/tile filling and no simdgroup matrix multiply,
//! double buffering, or register blocking; softmax uses a single GPU thread for
//! all three passes; F16/BF16/Q8_0/Q4_0/Q4_1/Q4_K/Q6_K GEMV decode on one
//! thread per row using aligned 16/32-bit payload loads where the block stride
//! allows it, with no `half4`/`float4` decoded-value vectorization or split-K;
//! single-head/GQA attention uses one thread per query (or query-head) row for
//! scores+softmax and one thread per output element for the weighted sum, with
//! a temporary scores buffer. Each call still allocates fresh input/output
//! buffers, commits a command buffer (attention uses one command buffer with
//! two encoders), and blocks on `waitUntilCompleted`, with no buffer pooling,
//! async streams, or events. The
//! `benchmark_cpu_vs_metal_representative_shapes` ignored test prints observed
//! CPU-vs-Metal timings on the local host; no performance claim beyond those
//! observations is made.

use std::cell::{Cell, RefCell};
use std::fmt;

use crate::tensors::DType;

/// Entry point name of the element-wise add kernel in [`MSL_SOURCE`].
pub const KERNEL_VECTOR_ADD: &str = "bi_vector_add";
/// Entry point name of the scalar F32 GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_GEMV_F32: &str = "bi_gemv_f32";
/// Entry point name of the `float4`-vectorized F32 GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_GEMV_F32_VEC4: &str = "bi_gemv_f32_vec4";
/// Entry point name of the scalar F32 matmul kernel in [`MSL_SOURCE`].
pub const KERNEL_MATMUL_F32: &str = "bi_matmul_f32";
/// Entry point name of the 16x16 threadgroup-tiled F32 matmul kernel in [`MSL_SOURCE`].
pub const KERNEL_MATMUL_F32_TILED: &str = "bi_matmul_f32_tiled";
/// Entry point name of the F32 softmax kernel in [`MSL_SOURCE`].
pub const KERNEL_SOFTMAX_F32: &str = "bi_softmax_f32";
/// Entry point name of the block dequantize kernel in [`MSL_SOURCE`].
pub const KERNEL_BLOCK_DEQUANTIZE_F32: &str = "bi_block_dequantize_f32";
/// Entry point name of the fused block-scaled GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_BLOCK_SCALED_GEMV_F32: &str = "bi_block_scaled_gemv_f32";
/// Entry point name of the fused SiLU-multiply kernel in [`MSL_SOURCE`].
pub const KERNEL_SILU_MUL_F32: &str = "bi_silu_mul_f32";
/// Entry point name of the attention scores + softmax kernel in [`MSL_SOURCE`].
pub const KERNEL_ATTENTION_SCORES_SOFTMAX: &str = "bi_attention_scores_softmax";
/// Entry point name of the attention weighted-sum kernel in [`MSL_SOURCE`].
pub const KERNEL_ATTENTION_WEIGHTED_SUM: &str = "bi_attention_weighted_sum";
/// Entry point name of the F16 block-scaled GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_GEMV_F16_BLOCK_SCALED_F32: &str = "bi_gemv_f16_block_scaled_f32";
/// Entry point name of the BF16 block-scaled GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_GEMV_BF16_BLOCK_SCALED_F32: &str = "bi_gemv_bf16_block_scaled_f32";
/// Entry point name of the native Q8_0 fused GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_Q8_0_GEMV_F32: &str = "bi_q8_0_gemv_f32";
/// Entry point name of the native Q4_0 fused GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_Q4_0_GEMV_F32: &str = "bi_q4_0_gemv_f32";
/// Entry point name of the native Q4_1 fused GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_Q4_1_GEMV_F32: &str = "bi_q4_1_gemv_f32";
/// Entry point name of the native Q4_K fused GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_Q4_K_GEMV_F32: &str = "bi_q4_k_gemv_f32";
/// Entry point name of the native Q6_K fused GEMV kernel in [`MSL_SOURCE`].
pub const KERNEL_Q6_K_GEMV_F32: &str = "bi_q6_k_gemv_f32";
/// Entry point name of the batched Q4_0 GEMM kernel in [`MSL_SOURCE`].
pub const KERNEL_Q4_0_GEMM_F32: &str = "bi_q4_0_gemm_f32";
/// Entry point name of the batched Q4_1 GEMM kernel in [`MSL_SOURCE`].
pub const KERNEL_Q4_1_GEMM_F32: &str = "bi_q4_1_gemm_f32";
/// Entry point name of the batched Q4_K GEMM kernel in [`MSL_SOURCE`].
pub const KERNEL_Q4_K_GEMM_F32: &str = "bi_q4_k_gemm_f32";
/// Entry point name of the batched Q6_K GEMM kernel in [`MSL_SOURCE`].
pub const KERNEL_Q6_K_GEMM_F32: &str = "bi_q6_k_gemm_f32";
/// Entry point name of the batched Q8_0 GEMM kernel in [`MSL_SOURCE`].
pub const KERNEL_Q8_0_GEMM_F32: &str = "bi_q8_0_gemm_f32";
/// Entry point name of the RMSNorm kernel in [`MSL_SOURCE`].
pub const KERNEL_RMS_NORM_F32: &str = "bi_rms_norm_f32";
/// Entry point name of the LayerNorm kernel in [`MSL_SOURCE`].
pub const KERNEL_LAYER_NORM_F32: &str = "bi_layer_norm_f32";
/// Entry point name of the in-place RoPE kernel in [`MSL_SOURCE`].
pub const KERNEL_ROPE_F32: &str = "bi_rope_f32";
/// Entry point name of the element-wise SiLU kernel in [`MSL_SOURCE`].
pub const KERNEL_SILU_F32: &str = "bi_silu_f32";
/// Entry point name of the multi-head/GQA scores+softmax kernel in [`MSL_SOURCE`].
pub const KERNEL_GQA_SCORES_SOFTMAX: &str = "bi_gqa_scores_softmax";
/// Entry point name of the multi-head/GQA weighted-sum kernel in [`MSL_SOURCE`].
pub const KERNEL_GQA_WEIGHTED_SUM: &str = "bi_gqa_weighted_sum";

/// The complete MSL program compiled at runtime by [`MetalDevice::new`].
///
/// All buffers use `float` (F32) and row-major contiguous indexing. `rows`,
/// `cols`, and `inner` are passed as `uint` scalars; callers must keep every
/// count and index within `u32::MAX` (the Rust API validates this before
/// dispatch).
pub const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Bit-exact ports of the crate's scalar codecs (tensors::f16_to_f32 /
// tensors::bf16_to_f32): finite values are exact, signed zero and subnormals
// are preserved, and half NaNs keep their payload shifted left by 13 bits.
inline float bi_f16_to_f32(ushort bits) {
    uint b = uint(bits);
    uint sign = (b & 0x8000u) << 16;
    uint exponent = (b >> 10) & 0x1fu;
    uint mantissa = b & 0x03ffu;
    if (exponent == 0x1fu) {
        return as_type<float>(sign | 0x7f800000u | (mantissa << 13));
    }
    if (exponent == 0u) {
        float magnitude = float(mantissa) * as_type<float>(0x33800000u);
        return (sign != 0u) ? -magnitude : magnitude;
    }
    return as_type<float>(sign | ((exponent + 112u) << 23) | (mantissa << 13));
}

inline float bi_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Little-endian 16/32-bit loads for the quantized block payloads. Block
// strides are always a multiple of the load alignment: Q4_0 18 bytes (u16),
// Q4_1 20 bytes (u32 payload at +4), Q4_K 144 bytes (u32 payload at +16),
// Q6_K 210 bytes (u16 payloads at +0/+128/+192).
inline uint bi_u8_from_u16(device const ushort *words, uint index) {
    uint word = uint(words[index >> 1u]);
    return (word >> ((index & 1u) * 8u)) & 0xffu;
}

inline uint bi_u8_from_u32(device const uint *words, uint index) {
    uint word = words[index >> 2u];
    return (word >> ((index & 3u) * 8u)) & 0xffu;
}

inline float bi_i8_to_f32(uint byte) {
    int value = int(byte);
    if (value >= 128) {
        value -= 256;
    }
    return float(value);
}

struct bi_scale_min_pair {
    uint scale;
    uint min;
};

// Port of tensors::get_scale_min_k4: six-bit scale/min unpacking for Q4_K.
inline bi_scale_min_pair bi_scale_min_k4(uint j, device const uint *scales) {
    bi_scale_min_pair result;
    if (j < 4u) {
        result.scale = bi_u8_from_u32(scales, j) & 63u;
        result.min = bi_u8_from_u32(scales, j + 4u) & 63u;
    } else {
        uint current = bi_u8_from_u32(scales, j);
        uint current_plus4 = bi_u8_from_u32(scales, j + 4u);
        uint current_minus4 = bi_u8_from_u32(scales, j - 4u);
        result.scale = (current_plus4 & 15u) | ((current_minus4 >> 6u) << 4u);
        result.min = (current_plus4 >> 4u) | ((current >> 6u) << 4u);
    }
    return result;
}

kernel void bi_vector_add(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    out[gid] = a[gid] + b[gid];
}

kernel void bi_gemv_f32(
    device const float *matrix [[buffer(0)]],
    device const float *vector [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &cols [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    float acc = 0.0f;
    uint base = gid * cols;
    for (uint c = 0; c < cols; ++c) {
        acc += matrix[base + c] * vector[c];
    }
    out[gid] = acc;
}

kernel void bi_matmul_f32(
    device const float *lhs [[buffer(0)]],
    device const float *rhs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &inner [[buffer(4)]],
    constant uint &cols [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = rows * cols;
    if (gid >= total) {
        return;
    }
    uint row = gid / cols;
    uint col = gid % cols;
    float acc = 0.0f;
    for (uint k = 0; k < inner; ++k) {
        acc += lhs[row * inner + k] * rhs[k * cols + col];
    }
    out[gid] = acc;
}

kernel void bi_softmax_f32(
    device const float *input [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid != 0) {
        return;
    }
    float max_value = input[0];
    for (uint i = 1; i < n; ++i) {
        max_value = fmax(max_value, input[i]);
    }
    float sum = 0.0f;
    for (uint i = 0; i < n; ++i) {
        sum += exp(input[i] - max_value);
    }
    float inv_sum = 1.0f / sum;
    for (uint i = 0; i < n; ++i) {
        out[i] = exp(input[i] - max_value) * inv_sum;
    }
}

kernel void bi_gemv_f32_vec4(
    device const float *matrix [[buffer(0)]],
    device const float *vector [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &cols4 [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    uint cols = cols4 * 4;
    device const float4 *row4 = (device const float4 *)(matrix + gid * cols);
    device const float4 *vec4 = (device const float4 *)vector;
    float4 acc = float4(0.0f);
    for (uint c = 0; c < cols4; ++c) {
        acc += row4[c] * vec4[c];
    }
    out[gid] = (acc.x + acc.y) + (acc.z + acc.w);
}

kernel void bi_matmul_f32_tiled(
    device const float *lhs [[buffer(0)]],
    device const float *rhs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &inner [[buffer(4)]],
    constant uint &cols [[buffer(5)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 gid [[thread_position_in_grid]])
{
    threadgroup float tile_lhs[256];
    threadgroup float tile_rhs[256];
    uint lx = tid.x;
    uint ly = tid.y;
    uint tile_row = gid.y - ly;
    uint tile_col = gid.x - lx;
    float acc = 0.0f;
    for (uint k_base = 0; k_base < inner; k_base += 16) {
        uint lhs_row = tile_row + ly;
        uint lhs_col = k_base + lx;
        tile_lhs[ly * 16 + lx] = (lhs_row < rows && lhs_col < inner)
            ? lhs[lhs_row * inner + lhs_col]
            : 0.0f;
        uint rhs_row = k_base + ly;
        uint rhs_col = tile_col + lx;
        tile_rhs[ly * 16 + lx] = (rhs_row < inner && rhs_col < cols)
            ? rhs[rhs_row * cols + rhs_col]
            : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 16; ++kk) {
            acc += tile_lhs[ly * 16 + kk] * tile_rhs[kk * 16 + lx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid.y < rows && gid.x < cols) {
        out[gid.y * cols + gid.x] = acc;
    }
}

kernel void bi_block_dequantize_f32(
    device const float *values [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &block_size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    out[gid] = values[gid] * scales[gid / block_size];
}

kernel void bi_block_scaled_gemv_f32(
    device const float *matrix [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const float *vector [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &cols [[buffer(5)]],
    constant uint &block_size [[buffer(6)]],
    constant uint &blocks_per_row [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    float acc = 0.0f;
    uint row_base = gid * cols;
    uint scale_base = gid * blocks_per_row;
    for (uint c = 0; c < cols; ++c) {
        uint block = c / block_size;
        acc += (matrix[row_base + c] * scales[scale_base + block]) * vector[c];
    }
    out[gid] = acc;
}

kernel void bi_silu_mul_f32(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    float x = gate[gid];
    out[gid] = (x / (1.0f + exp(-x))) * up[gid];
}

kernel void bi_attention_scores_softmax(
    device const float *query [[buffer(0)]],
    device const float *key [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant uint &n_queries [[buffer(3)]],
    constant uint &n_keys [[buffer(4)]],
    constant uint &head_dim [[buffer(5)]],
    constant float &scale [[buffer(6)]],
    constant uint &causal [[buffer(7)]],
    uint q [[thread_position_in_grid]])
{
    if (q >= n_queries) {
        return;
    }
    device const float *qrow = query + q * head_dim;
    device float *srow = scores + q * n_keys;
    float max_score = -INFINITY;
    for (uint k = 0; k < n_keys; ++k) {
        if (causal != 0 && k > q) {
            srow[k] = -INFINITY;
            continue;
        }
        device const float *krow = key + k * head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; ++d) {
            dot += qrow[d] * krow[d];
        }
        float score = dot * scale;
        srow[k] = score;
        max_score = fmax(max_score, score);
    }
    float sum = 0.0f;
    for (uint k = 0; k < n_keys; ++k) {
        float e = exp(srow[k] - max_score);
        srow[k] = e;
        sum += e;
    }
    float inv_sum = 1.0f / sum;
    for (uint k = 0; k < n_keys; ++k) {
        srow[k] *= inv_sum;
    }
}

kernel void bi_attention_weighted_sum(
    device const float *scores [[buffer(0)]],
    device const float *value [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n_queries [[buffer(3)]],
    constant uint &n_keys [[buffer(4)]],
    constant uint &head_dim [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = n_queries * head_dim;
    if (gid >= total) {
        return;
    }
    uint q = gid / head_dim;
    uint d = gid % head_dim;
    float acc = 0.0f;
    for (uint k = 0; k < n_keys; ++k) {
        acc += scores[q * n_keys + k] * value[k * head_dim + d];
    }
    out[gid] = acc;
}

kernel void bi_gemv_f16_block_scaled_f32(
    device const ushort *matrix [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const float *vector [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &cols [[buffer(5)]],
    constant uint &block_size [[buffer(6)]],
    constant uint &blocks_per_row [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    float acc = 0.0f;
    uint row_base = gid * cols;
    uint scale_base = gid * blocks_per_row;
    for (uint c = 0; c < cols; ++c) {
        uint block = c / block_size;
        float value = bi_f16_to_f32(matrix[row_base + c]);
        acc += (value * scales[scale_base + block]) * vector[c];
    }
    out[gid] = acc;
}

kernel void bi_gemv_bf16_block_scaled_f32(
    device const ushort *matrix [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device const float *vector [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &cols [[buffer(5)]],
    constant uint &block_size [[buffer(6)]],
    constant uint &blocks_per_row [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    float acc = 0.0f;
    uint row_base = gid * cols;
    uint scale_base = gid * blocks_per_row;
    for (uint c = 0; c < cols; ++c) {
        uint block = c / block_size;
        float value = bi_bf16_to_f32(matrix[row_base + c]);
        acc += (value * scales[scale_base + block]) * vector[c];
    }
    out[gid] = acc;
}

kernel void bi_q8_0_gemv_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vector [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    float acc = 0.0f;
    uint row_block_base = gid * blocks_per_row;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 34;
        ushort scale_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float scale = bi_f16_to_f32(scale_bits);
        uint vector_base = b * 32;
        for (uint j = 0; j < 32; ++j) {
            int q = int(block[2 + j]);
            if (q >= 128) {
                q -= 256;
            }
            acc += (float(q) * scale) * vector[vector_base + j];
        }
    }
    out[gid] = acc;
}

kernel void bi_gqa_scores_softmax(
    device const float *query [[buffer(0)]],
    device const float *key [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant uint &n_queries [[buffer(3)]],
    constant uint &n_keys [[buffer(4)]],
    constant uint &n_heads [[buffer(5)]],
    constant uint &n_kv_heads [[buffer(6)]],
    constant uint &group_size [[buffer(7)]],
    constant uint &head_dim [[buffer(8)]],
    constant float &scale [[buffer(9)]],
    constant uint &causal [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    uint total_rows = n_queries * n_heads;
    if (gid >= total_rows) {
        return;
    }
    uint q = gid / n_heads;
    uint h = gid % n_heads;
    uint kv_head = h / group_size;
    device const float *qrow = query + gid * head_dim;
    device float *srow = scores + gid * n_keys;
    uint allowed = n_keys;
    if (causal != 0) {
        allowed = (n_keys - n_queries) + q + 1;
    }
    float max_score = -INFINITY;
    for (uint k = 0; k < n_keys; ++k) {
        if (k >= allowed) {
            srow[k] = -INFINITY;
            continue;
        }
        device const float *krow = key + (k * n_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; ++d) {
            dot += qrow[d] * krow[d];
        }
        float score = dot * scale;
        srow[k] = score;
        max_score = fmax(max_score, score);
    }
    float sum = 0.0f;
    for (uint k = 0; k < n_keys; ++k) {
        float e = exp(srow[k] - max_score);
        srow[k] = e;
        sum += e;
    }
    float inv_sum = 1.0f / sum;
    for (uint k = 0; k < n_keys; ++k) {
        srow[k] *= inv_sum;
    }
}

kernel void bi_gqa_weighted_sum(
    device const float *scores [[buffer(0)]],
    device const float *value [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n_queries [[buffer(3)]],
    constant uint &n_keys [[buffer(4)]],
    constant uint &n_heads [[buffer(5)]],
    constant uint &n_kv_heads [[buffer(6)]],
    constant uint &group_size [[buffer(7)]],
    constant uint &head_dim [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = n_queries * n_heads * head_dim;
    if (gid >= total) {
        return;
    }
    uint d = gid % head_dim;
    uint row = gid / head_dim;
    uint h = row % n_heads;
    uint kv_head = h / group_size;
    device const float *srow = scores + row * n_keys;
    float acc = 0.0f;
    for (uint k = 0; k < n_keys; ++k) {
        acc += srow[k] * value[(k * n_kv_heads + kv_head) * head_dim + d];
    }
    out[gid] = acc;
}

// GGML Q4_0 fused dequantize + GEMV. Block: 18 bytes = F16 d + 16 bytes of
// nibbles; element j (0..15) = low nibble[j] - 8, element j+16 = high nibble[j] - 8.
kernel void bi_q4_0_gemv_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vector [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    float acc = 0.0f;
    uint row_block_base = gid * blocks_per_row;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 18u;
        ushort d_bits = *((device const ushort *)block);
        float d = bi_f16_to_f32(d_bits);
        device const ushort *payload = (device const ushort *)(block + 2u);
        uint vector_base = b * 32u;
        for (uint j = 0; j < 16u; ++j) {
            uint byte = bi_u8_from_u16(payload, j);
            float value = float(int(byte & 15u) - 8) * d;
            acc += value * vector[vector_base + j];
        }
        for (uint j = 0; j < 16u; ++j) {
            uint byte = bi_u8_from_u16(payload, j);
            float value = float(int(byte >> 4u) - 8) * d;
            acc += value * vector[vector_base + 16u + j];
        }
    }
    out[gid] = acc;
}

// GGML Q4_1 fused dequantize + GEMV. Block: 20 bytes = F16 d + F16 m + 16
// bytes of nibbles; element j = low nibble[j] * d + m, element j+16 = high.
kernel void bi_q4_1_gemv_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vector [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    float acc = 0.0f;
    uint row_block_base = gid * blocks_per_row;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 20u;
        ushort d_bits = *((device const ushort *)block);
        ushort m_bits = *((device const ushort *)(block + 2u));
        float d = bi_f16_to_f32(d_bits);
        float m = bi_f16_to_f32(m_bits);
        device const uint *payload = (device const uint *)(block + 4u);
        uint vector_base = b * 32u;
        for (uint j = 0; j < 16u; ++j) {
            uint byte = bi_u8_from_u32(payload, j);
            float value = (float(byte & 15u) * d) + m;
            acc += value * vector[vector_base + j];
        }
        for (uint j = 0; j < 16u; ++j) {
            uint byte = bi_u8_from_u32(payload, j);
            float value = (float(byte >> 4u) * d) + m;
            acc += value * vector[vector_base + 16u + j];
        }
    }
    out[gid] = acc;
}

// GGML Q4_K fused dequantize + GEMV. Block: 144 bytes = F16 d + F16 dmin +
// 12 scale/min bytes + 128 packed nibble bytes, 256 elements. The byte index
// and output element order match tensors::dequantize_q4_k exactly.
kernel void bi_q4_k_gemv_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vector [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    float acc = 0.0f;
    uint row_block_base = gid * blocks_per_row;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 144u;
        ushort d_bits = *((device const ushort *)block);
        ushort dmin_bits = *((device const ushort *)(block + 2u));
        float d = bi_f16_to_f32(d_bits);
        float dmin = bi_f16_to_f32(dmin_bits);
        device const uint *scale_words = (device const uint *)(block + 4u);
        device const uint *qs_words = (device const uint *)(block + 16u);
        uint vector_base = b * 256u;
        for (uint g = 0; g < 4u; ++g) {
            bi_scale_min_pair s0 = bi_scale_min_k4(2u * g, scale_words);
            bi_scale_min_pair s1 = bi_scale_min_k4(2u * g + 1u, scale_words);
            float d0 = d * float(s0.scale);
            float n0 = dmin * float(s0.min);
            float d1 = d * float(s1.scale);
            float n1 = dmin * float(s1.min);
            for (uint l = 0; l < 32u; ++l) {
                uint byte = bi_u8_from_u32(qs_words, 32u * g + l);
                float value = (d0 * float(byte & 15u)) - n0;
                acc += value * vector[vector_base + 64u * g + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                uint byte = bi_u8_from_u32(qs_words, 32u * g + l);
                float value = (d1 * float(byte >> 4u)) - n1;
                acc += value * vector[vector_base + 64u * g + 32u + l];
            }
        }
    }
    out[gid] = acc;
}

// GGML Q6_K fused dequantize + GEMV. Block: 210 bytes = 128 ql + 64 qh +
// 16 signed scale bytes + F16 d, 256 elements. Element order and scale
// indices match tensors::dequantize_q6_k exactly.
kernel void bi_q6_k_gemv_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vector [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) {
        return;
    }
    float acc = 0.0f;
    uint row_block_base = gid * blocks_per_row;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 210u;
        device const ushort *ql_words = (device const ushort *)block;
        device const ushort *qh_words = (device const ushort *)(block + 128u);
        device const ushort *scale_words = (device const ushort *)(block + 192u);
        ushort d_bits = *((device const ushort *)(block + 208u));
        float d = bi_f16_to_f32(d_bits);
        uint vector_base = b * 256u;
        for (uint n = 0; n < 2u; ++n) {
            uint half_base = 128u * n;
            for (uint l = 0; l < 32u; ++l) {
                uint h = bi_u8_from_u16(qh_words, 32u * n + l);
                uint a = bi_u8_from_u16(ql_words, 64u * n + l);
                uint s = 8u * n + (l >> 4u);
                float q0 = float(int((a & 15u) | ((h & 3u) << 4u)) - 32);
                float value = (d * bi_i8_to_f32(bi_u8_from_u16(scale_words, s))) * q0;
                acc += value * vector[vector_base + half_base + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                uint h = bi_u8_from_u16(qh_words, 32u * n + l);
                uint c = bi_u8_from_u16(ql_words, 64u * n + 32u + l);
                uint s = 8u * n + (l >> 4u);
                float q1 = float(int((c & 15u) | (((h >> 2u) & 3u) << 4u)) - 32);
                float value = (d * bi_i8_to_f32(bi_u8_from_u16(scale_words, s + 2u))) * q1;
                acc += value * vector[vector_base + half_base + 32u + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                uint h = bi_u8_from_u16(qh_words, 32u * n + l);
                uint a = bi_u8_from_u16(ql_words, 64u * n + l);
                uint s = 8u * n + (l >> 4u);
                float q2 = float(int((a >> 4u) | (((h >> 4u) & 3u) << 4u)) - 32);
                float value = (d * bi_i8_to_f32(bi_u8_from_u16(scale_words, s + 4u))) * q2;
                acc += value * vector[vector_base + half_base + 64u + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                uint h = bi_u8_from_u16(qh_words, 32u * n + l);
                uint c = bi_u8_from_u16(ql_words, 64u * n + 32u + l);
                uint s = 8u * n + (l >> 4u);
                float q3 = float(int((c >> 4u) | (((h >> 6u) & 3u) << 4u)) - 32);
                float value = (d * bi_i8_to_f32(bi_u8_from_u16(scale_words, s + 6u))) * q3;
                acc += value * vector[vector_base + half_base + 96u + l];
            }
        }
    }
    out[gid] = acc;
}
// Batched multi-token quantized GEMM kernels. Weights are uploaded once and
// shared by all tokens; `gid` covers tokens * rows with token-major output
// (`out[token * rows + row]`). Input vectors are row-major [tokens, cols].
kernel void bi_q4_0_gemm_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vectors [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = tokens * rows;
    if (gid >= total) {
        return;
    }
    uint token = gid / rows;
    uint row = gid % rows;
    float acc = 0.0f;
    uint row_block_base = row * blocks_per_row;
    uint token_vector_base = token * blocks_per_row * 32u;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 18u;
        ushort d_bits = *((device const ushort *)block);
        float d = bi_f16_to_f32(d_bits);
        device const ushort *payload = (device const ushort *)(block + 2u);
        uint vector_base = token_vector_base + b * 32u;
        for (uint j = 0; j < 16u; ++j) {
            uint byte = bi_u8_from_u16(payload, j);
            float value = float(int(byte & 15u) - 8) * d;
            acc += value * vectors[vector_base + j];
        }
        for (uint j = 0; j < 16u; ++j) {
            uint byte = bi_u8_from_u16(payload, j);
            float value = float(int(byte >> 4u) - 8) * d;
            acc += value * vectors[vector_base + 16u + j];
        }
    }
    out[gid] = acc;
}

kernel void bi_q4_1_gemm_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vectors [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = tokens * rows;
    if (gid >= total) {
        return;
    }
    uint token = gid / rows;
    uint row = gid % rows;
    float acc = 0.0f;
    uint row_block_base = row * blocks_per_row;
    uint token_vector_base = token * blocks_per_row * 32u;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 20u;
        ushort d_bits = *((device const ushort *)block);
        ushort m_bits = *((device const ushort *)(block + 2u));
        float d = bi_f16_to_f32(d_bits);
        float m = bi_f16_to_f32(m_bits);
        device const uint *payload = (device const uint *)(block + 4u);
        uint vector_base = token_vector_base + b * 32u;
        for (uint j = 0; j < 16u; ++j) {
            uint byte = bi_u8_from_u32(payload, j);
            float value = (float(byte & 15u) * d) + m;
            acc += value * vectors[vector_base + j];
        }
        for (uint j = 0; j < 16u; ++j) {
            uint byte = bi_u8_from_u32(payload, j);
            float value = (float(byte >> 4u) * d) + m;
            acc += value * vectors[vector_base + 16u + j];
        }
    }
    out[gid] = acc;
}

kernel void bi_q4_k_gemm_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vectors [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = tokens * rows;
    if (gid >= total) {
        return;
    }
    uint token = gid / rows;
    uint row = gid % rows;
    float acc = 0.0f;
    uint row_block_base = row * blocks_per_row;
    uint token_vector_base = token * blocks_per_row * 256u;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 144u;
        ushort d_bits = *((device const ushort *)block);
        ushort dmin_bits = *((device const ushort *)(block + 2u));
        float d = bi_f16_to_f32(d_bits);
        float dmin = bi_f16_to_f32(dmin_bits);
        device const uint *scale_words = (device const uint *)(block + 4u);
        device const uint *qs_words = (device const uint *)(block + 16u);
        uint vector_base = token_vector_base + b * 256u;
        for (uint g = 0; g < 4u; ++g) {
            bi_scale_min_pair s0 = bi_scale_min_k4(2u * g, scale_words);
            bi_scale_min_pair s1 = bi_scale_min_k4(2u * g + 1u, scale_words);
            float d0 = d * float(s0.scale);
            float n0 = dmin * float(s0.min);
            float d1 = d * float(s1.scale);
            float n1 = dmin * float(s1.min);
            for (uint l = 0; l < 32u; ++l) {
                uint byte = bi_u8_from_u32(qs_words, 32u * g + l);
                float value = (d0 * float(byte & 15u)) - n0;
                acc += value * vectors[vector_base + 64u * g + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                uint byte = bi_u8_from_u32(qs_words, 32u * g + l);
                float value = (d1 * float(byte >> 4u)) - n1;
                acc += value * vectors[vector_base + 64u * g + 32u + l];
            }
        }
    }
    out[gid] = acc;
}

kernel void bi_q6_k_gemm_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vectors [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = tokens * rows;
    if (gid >= total) {
        return;
    }
    uint token = gid / rows;
    uint row = gid % rows;
    float acc = 0.0f;
    uint row_block_base = row * blocks_per_row;
    uint token_vector_base = token * blocks_per_row * 256u;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 210u;
        device const ushort *ql_words = (device const ushort *)block;
        device const ushort *qh_words = (device const ushort *)(block + 128u);
        device const ushort *scale_words = (device const ushort *)(block + 192u);
        ushort d_bits = *((device const ushort *)(block + 208u));
        float d = bi_f16_to_f32(d_bits);
        uint vector_base = token_vector_base + b * 256u;
        for (uint n = 0; n < 2u; ++n) {
            uint half_base = 128u * n;
            for (uint l = 0; l < 32u; ++l) {
                uint h = bi_u8_from_u16(qh_words, 32u * n + l);
                uint a = bi_u8_from_u16(ql_words, 64u * n + l);
                uint s = 8u * n + (l >> 4u);
                float q0 = float(int((a & 15u) | ((h & 3u) << 4u)) - 32);
                float value = (d * bi_i8_to_f32(bi_u8_from_u16(scale_words, s))) * q0;
                acc += value * vectors[vector_base + half_base + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                uint h = bi_u8_from_u16(qh_words, 32u * n + l);
                uint c = bi_u8_from_u16(ql_words, 64u * n + 32u + l);
                uint s = 8u * n + (l >> 4u);
                float q1 = float(int((c & 15u) | (((h >> 2u) & 3u) << 4u)) - 32);
                float value = (d * bi_i8_to_f32(bi_u8_from_u16(scale_words, s + 2u))) * q1;
                acc += value * vectors[vector_base + half_base + 32u + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                uint h = bi_u8_from_u16(qh_words, 32u * n + l);
                uint a = bi_u8_from_u16(ql_words, 64u * n + l);
                uint s = 8u * n + (l >> 4u);
                float q2 = float(int((a >> 4u) | (((h >> 4u) & 3u) << 4u)) - 32);
                float value = (d * bi_i8_to_f32(bi_u8_from_u16(scale_words, s + 4u))) * q2;
                acc += value * vectors[vector_base + half_base + 64u + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                uint h = bi_u8_from_u16(qh_words, 32u * n + l);
                uint c = bi_u8_from_u16(ql_words, 64u * n + 32u + l);
                uint s = 8u * n + (l >> 4u);
                float q3 = float(int((c >> 4u) | (((h >> 6u) & 3u) << 4u)) - 32);
                float value = (d * bi_i8_to_f32(bi_u8_from_u16(scale_words, s + 6u))) * q3;
                acc += value * vectors[vector_base + half_base + 96u + l];
            }
        }
    }
    out[gid] = acc;
}

kernel void bi_q8_0_gemm_f32(
    device const uchar *blocks [[buffer(0)]],
    device const float *vectors [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &blocks_per_row [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = tokens * rows;
    if (gid >= total) {
        return;
    }
    uint token = gid / rows;
    uint row = gid % rows;
    float acc = 0.0f;
    uint row_block_base = row * blocks_per_row;
    uint token_vector_base = token * blocks_per_row * 32u;
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = blocks + (row_block_base + b) * 34u;
        ushort scale_bits = ushort(block[0]) | (ushort(block[1]) << 8);
        float scale = bi_f16_to_f32(scale_bits);
        uint vector_base = token_vector_base + b * 32u;
        for (uint j = 0; j < 32u; ++j) {
            int q = int(block[2 + j]);
            if (q >= 128) {
                q -= 256;
            }
            acc += (float(q) * scale) * vectors[vector_base + j];
        }
    }
    out[gid] = acc;
}

// Fused normalization, RoPE, and SiLU primitives. RMSNorm/LayerNorm use one
// threadgroup per vector with a power-of-two group size <= 256; the caller
// launches exactly one threadgroup. RoPE rotates one element pair per thread;
// input/output are the same in-place buffer for the RoPE kernel.
kernel void bi_rms_norm_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant float &eps [[buffer(4)]],
    constant uint &group_size [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float shared[256];
    float local_sum = 0.0f;
    for (uint i = tid; i < n; i += group_size) {
        float value = input[i];
        local_sum += value * value;
    }
    shared[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = group_size >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(shared[0] / float(n) + eps);
    for (uint i = tid; i < n; i += group_size) {
        out[i] = input[i] * inv_rms * weight[i];
    }
}

kernel void bi_layer_norm_f32(
    device const float *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    constant uint &group_size [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float shared[256];
    float local_sum = 0.0f;
    for (uint i = tid; i < n; i += group_size) {
        local_sum += input[i];
    }
    shared[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = group_size >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = shared[0] / float(n);
    float local_sq = 0.0f;
    for (uint i = tid; i < n; i += group_size) {
        float delta = input[i] - mean;
        local_sq += delta * delta;
    }
    shared[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = group_size >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(shared[0] / float(n) + eps);
    for (uint i = tid; i < n; i += group_size) {
        out[i] = (input[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

kernel void bi_rope_f32(
    device float *data [[buffer(0)]],
    constant uint &num_heads [[buffer(1)]],
    constant uint &head_dim [[buffer(2)]],
    constant uint &rotary_dim [[buffer(3)]],
    constant float &base [[buffer(4)]],
    constant uint &start_position [[buffer(5)]],
    constant uint &adjacent [[buffer(6)]],
    constant uint &total_pairs [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= total_pairs) {
        return;
    }
    uint pair_half = rotary_dim >> 1u;
    uint pair = gid % pair_half;
    uint head_linear = gid / pair_half;
    uint seq_index = head_linear / num_heads;
    uint head_index = head_linear % num_heads;
    uint base_index = (seq_index * num_heads + head_index) * head_dim;
    uint i_index;
    uint j_index;
    if (adjacent != 0u) {
        i_index = 2u * pair;
        j_index = i_index + 1u;
    } else {
        i_index = pair;
        j_index = pair + pair_half;
    }
    float exponent = -2.0f * float(pair) / float(rotary_dim);
    float angle = float(start_position + seq_index) * powr(base, exponent);
    float cosine = cos(angle);
    float sine = sin(angle);
    float x_i = data[base_index + i_index];
    float x_j = data[base_index + j_index];
    data[base_index + i_index] = x_i * cosine - x_j * sine;
    data[base_index + j_index] = x_i * sine + x_j * cosine;
}

kernel void bi_silu_f32(
    device const float *input [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) {
        return;
    }
    float x = input[gid];
    out[gid] = x / (1.0f + exp(-x));
}

"#;

/// Typed failure of the Metal compute slice.
///
/// The enum is deliberately closed and `Clone + PartialEq + Eq` so callers and
/// tests can match on failures and log reasons; it implements `Display` and
/// `std::error::Error`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetalError {
    /// This target has no Metal implementation (for example non-macOS builds).
    Unavailable { detail: String },
    /// Metal is compiled in, but `MTLCreateSystemDefaultDevice` returned null.
    NoDevice,
    /// Runtime compilation of [`MSL_SOURCE`] failed in `newLibraryWithSource`.
    ShaderCompile { detail: String },
    /// A compiled library did not contain the named kernel function.
    MissingKernel {
        kernel: &'static str,
        detail: String,
    },
    /// Creating a compute pipeline state for a kernel failed.
    Pipeline {
        kernel: &'static str,
        detail: String,
    },
    /// Shape, empty-input, overflow, or `u32` index-limit validation failed.
    Shape {
        operation: &'static str,
        detail: String,
    },
    /// An input or output buffer would exceed the device's `maxBufferLength`.
    BufferTooLarge {
        operation: &'static str,
        bytes: usize,
        limit: u64,
    },
    /// The committed command buffer finished with a non-`Completed` status.
    Command {
        operation: &'static str,
        detail: String,
    },
    /// A scalar argument (for example an attention scale) is not usable.
    InvalidArgument {
        operation: &'static str,
        detail: String,
    },
    /// An operation that requires finite F32 values received a NaN or infinity
    /// at `index`.
    NonFiniteInput {
        operation: &'static str,
        index: usize,
    },
}

impl MetalError {
    fn shape(operation: &'static str, detail: impl Into<String>) -> Self {
        Self::Shape {
            operation,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable { detail } => write!(f, "Metal unavailable: {detail}"),
            Self::NoDevice => write!(f, "Metal is not available: no system-default device"),
            Self::ShaderCompile { detail } => write!(f, "Metal shader compilation failed: {detail}"),
            Self::MissingKernel { kernel, detail } => {
                write!(f, "Metal kernel `{kernel}` was not found in the compiled library: {detail}")
            }
            Self::Pipeline { kernel, detail } => {
                write!(f, "Metal pipeline creation for `{kernel}` failed: {detail}")
            }
            Self::Shape { operation, detail } => {
                write!(f, "Metal operation `{operation}` rejected its input shape: {detail}")
            }
            Self::BufferTooLarge {
                operation,
                bytes,
                limit,
            } => write!(
                f,
                "Metal operation `{operation}` buffer of {bytes} bytes exceeds device maxBufferLength {limit}"
            ),
            Self::Command { operation, detail } => {
                write!(f, "Metal command buffer for `{operation}` failed: {detail}")
            }
            Self::InvalidArgument { operation, detail } => {
                write!(f, "Metal operation `{operation}` rejected a scalar argument: {detail}")
            }
            Self::NonFiniteInput { operation, index } => {
                write!(f, "Metal operation `{operation}` requires finite F32 input; index {index} is not finite")
            }
        }
    }
}

impl std::error::Error for MetalError {}

/// Host-visible metadata of an open Metal device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalDeviceInfo {
    /// `MTLDevice.name`, for example `"Apple M6"`.
    pub name: String,
    /// `MTLDevice.maxBufferLength` in bytes.
    pub max_buffer_length: u64,
    /// `MTLDevice.maxThreadsPerThreadgroup.width`.
    pub max_threads_per_threadgroup: u64,
}

/// Which compute unit a [`MetalBackend`] call used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeUnit {
    /// The operation ran on the Apple Metal GPU.
    Metal,
    /// The operation ran on the scalar CPU implementation; the string is the
    /// reason recorded when the backend was opened or when a GPU dispatch
    /// failed.
    CpuFallback { reason: String },
}

impl ComputeUnit {
    /// Whether this execution unit is the Metal GPU.
    pub fn is_metal(&self) -> bool {
        matches!(self, Self::Metal)
    }
}

/// Result of a `*_with_fallback` call: the value plus the unit that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct FallbackResult<T> {
    pub value: T,
    pub unit: ComputeUnit,
}

fn validate_vector_add(a: &[f32], b: &[f32]) -> Result<(), MetalError> {
    const OP: &str = "vector_add";
    if a.is_empty() {
        return Err(MetalError::shape(OP, "inputs must be non-empty"));
    }
    if a.len() != b.len() {
        return Err(MetalError::shape(
            OP,
            format!(
                "length mismatch: a has {} elements, b has {}",
                a.len(),
                b.len()
            ),
        ));
    }
    ensure_u32_len(OP, "input", a.len())
}

fn validate_gemv(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    vector: &[f32],
) -> Result<(), MetalError> {
    const OP: &str = "gemv_f32";
    if rows == 0 || cols == 0 {
        return Err(MetalError::shape(
            OP,
            format!("matrix dimensions must be positive, got {rows} x {cols}"),
        ));
    }
    let matrix_len = checked_product(OP, "matrix rows * cols", rows, cols)?;
    if matrix.len() != matrix_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "matrix has {} elements, expected rows * cols = {rows} * {cols} = {matrix_len}",
                matrix.len()
            ),
        ));
    }
    if vector.len() != cols {
        return Err(MetalError::shape(
            OP,
            format!(
                "vector has {} elements, expected cols = {cols}",
                vector.len()
            ),
        ));
    }
    ensure_u32_len(OP, "matrix rows", rows)?;
    ensure_u32_len(OP, "matrix cols", cols)?;
    ensure_u32_len(OP, "matrix elements", matrix_len)
}

fn validate_matmul(
    lhs: &[f32],
    rows: usize,
    inner: usize,
    rhs: &[f32],
    cols: usize,
) -> Result<(), MetalError> {
    const OP: &str = "matmul_f32";
    if rows == 0 || inner == 0 || cols == 0 {
        return Err(MetalError::shape(
            OP,
            format!("matrix dimensions must be positive, got lhs {rows} x {inner}, rhs {inner} x {cols}"),
        ));
    }
    let lhs_len = checked_product(OP, "lhs rows * inner", rows, inner)?;
    let rhs_len = checked_product(OP, "rhs inner * cols", inner, cols)?;
    let out_len = checked_product(OP, "output rows * cols", rows, cols)?;
    if lhs.len() != lhs_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "lhs has {} elements, expected rows * inner = {rows} * {inner} = {lhs_len}",
                lhs.len()
            ),
        ));
    }
    if rhs.len() != rhs_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "rhs has {} elements, expected inner * cols = {inner} * {cols} = {rhs_len}",
                rhs.len()
            ),
        ));
    }
    ensure_u32_len(OP, "lhs rows", rows)?;
    ensure_u32_len(OP, "inner dimension", inner)?;
    ensure_u32_len(OP, "rhs cols", cols)?;
    ensure_u32_len(OP, "lhs elements", lhs_len)?;
    ensure_u32_len(OP, "rhs elements", rhs_len)?;
    ensure_u32_len(OP, "output elements", out_len)
}

fn validate_softmax(input: &[f32]) -> Result<(), MetalError> {
    const OP: &str = "softmax_f32";
    if input.is_empty() {
        return Err(MetalError::shape(OP, "input must be non-empty"));
    }
    ensure_u32_len(OP, "input", input.len())?;
    if let Some((index, _)) = input
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(MetalError::NonFiniteInput {
            operation: OP,
            index,
        });
    }
    Ok(())
}

fn validate_block_dequantize(
    values: &[f32],
    scales: &[f32],
    block_size: usize,
) -> Result<(), MetalError> {
    const OP: &str = "block_dequantize_f32";
    if block_size == 0 {
        return Err(MetalError::shape(OP, "block_size must be positive"));
    }
    if values.is_empty() {
        return Err(MetalError::shape(OP, "values must be non-empty"));
    }
    if !values.len().is_multiple_of(block_size) {
        return Err(MetalError::shape(
            OP,
            format!(
                "values length {} is not a multiple of block_size {block_size}",
                values.len()
            ),
        ));
    }
    let blocks = values.len() / block_size;
    if scales.len() != blocks {
        return Err(MetalError::shape(
            OP,
            format!(
                "scales has {} elements, expected values.len() / block_size = {blocks}",
                scales.len()
            ),
        ));
    }
    ensure_u32_len(OP, "values", values.len())?;
    ensure_u32_len(OP, "scales", scales.len())?;
    ensure_u32_len(OP, "block_size", block_size)
}

fn validate_block_scaled_gemv(
    matrix: &[f32],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
    vector: &[f32],
) -> Result<(), MetalError> {
    const OP: &str = "block_scaled_gemv_f32";
    if rows == 0 || cols == 0 || block_size == 0 {
        return Err(MetalError::shape(
            OP,
            format!(
                "rows, cols, and block_size must be positive, got rows={rows}, cols={cols}, block_size={block_size}"
            ),
        ));
    }
    if !cols.is_multiple_of(block_size) {
        return Err(MetalError::shape(
            OP,
            format!("cols {cols} must be a multiple of block_size {block_size}"),
        ));
    }
    let blocks_per_row = cols / block_size;
    let matrix_len = checked_product(OP, "matrix rows * cols", rows, cols)?;
    let scales_len = checked_product(OP, "scales rows * blocks_per_row", rows, blocks_per_row)?;
    if matrix.len() != matrix_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "matrix has {} elements, expected rows * cols = {matrix_len}",
                matrix.len()
            ),
        ));
    }
    if scales.len() != scales_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "scales has {} elements, expected rows * blocks_per_row = {scales_len}",
                scales.len()
            ),
        ));
    }
    if vector.len() != cols {
        return Err(MetalError::shape(
            OP,
            format!(
                "vector has {} elements, expected cols = {cols}",
                vector.len()
            ),
        ));
    }
    ensure_u32_len(OP, "matrix rows", rows)?;
    ensure_u32_len(OP, "matrix cols", cols)?;
    ensure_u32_len(OP, "block_size", block_size)?;
    ensure_u32_len(OP, "blocks_per_row", blocks_per_row)?;
    ensure_u32_len(OP, "matrix elements", matrix_len)?;
    ensure_u32_len(OP, "scales elements", scales_len)
}

fn validate_f16_bf16_block_scaled(
    operation: &'static str,
    matrix: &[u16],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block_size: usize,
    vector: &[f32],
) -> Result<(), MetalError> {
    if rows == 0 || cols == 0 || block_size == 0 {
        return Err(MetalError::shape(
            operation,
            format!(
                "rows, cols, and block_size must be positive, got rows={rows}, cols={cols}, block_size={block_size}"
            ),
        ));
    }
    if !cols.is_multiple_of(block_size) {
        return Err(MetalError::shape(
            operation,
            format!("cols {cols} must be a multiple of block_size {block_size}"),
        ));
    }
    let blocks_per_row = cols / block_size;
    let matrix_len = checked_product(operation, "matrix rows * cols", rows, cols)?;
    let scales_len = checked_product(
        operation,
        "scales rows * blocks_per_row",
        rows,
        blocks_per_row,
    )?;
    if matrix.len() != matrix_len {
        return Err(MetalError::shape(
            operation,
            format!(
                "matrix has {} 16-bit elements, expected rows * cols = {matrix_len}",
                matrix.len()
            ),
        ));
    }
    if scales.len() != scales_len {
        return Err(MetalError::shape(
            operation,
            format!(
                "scales has {} elements, expected rows * blocks_per_row = {scales_len}",
                scales.len()
            ),
        ));
    }
    if vector.len() != cols {
        return Err(MetalError::shape(
            operation,
            format!(
                "vector has {} elements, expected cols = {cols}",
                vector.len()
            ),
        ));
    }
    ensure_u32_len(operation, "matrix rows", rows)?;
    ensure_u32_len(operation, "matrix cols", cols)?;
    ensure_u32_len(operation, "block_size", block_size)?;
    ensure_u32_len(operation, "blocks_per_row", blocks_per_row)?;
    ensure_u32_len(operation, "matrix elements", matrix_len)?;
    ensure_u32_len(operation, "scales elements", scales_len)
}

fn validate_q8_0_gemv(
    blocks: &[u8],
    rows: usize,
    cols: usize,
    vector: &[f32],
) -> Result<(), MetalError> {
    const OP: &str = "q8_0_gemv_f32";
    if rows == 0 || cols == 0 {
        return Err(MetalError::shape(
            OP,
            format!("rows and cols must be positive, got rows={rows}, cols={cols}"),
        ));
    }
    if !cols.is_multiple_of(32) {
        return Err(MetalError::shape(
            OP,
            format!("cols {cols} must be a multiple of 32 for Q8_0 blocks"),
        ));
    }
    let blocks_per_row = cols / 32;
    let block_count = checked_product(OP, "blocks rows * blocks_per_row", rows, blocks_per_row)?;
    let byte_len = checked_product(OP, "Q8_0 block bytes (blocks * 34)", block_count, 34)?;
    if blocks.len() != byte_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "blocks has {} bytes, expected rows * blocks_per_row * 34 = {byte_len}",
                blocks.len()
            ),
        ));
    }
    if vector.len() != cols {
        return Err(MetalError::shape(
            OP,
            format!(
                "vector has {} elements, expected cols = {cols}",
                vector.len()
            ),
        ));
    }
    ensure_u32_len(OP, "rows", rows)?;
    ensure_u32_len(OP, "cols", cols)?;
    ensure_u32_len(OP, "blocks_per_row", blocks_per_row)?;
    ensure_u32_len(OP, "block bytes", byte_len)
}

#[allow(clippy::too_many_arguments)]
fn validate_gqa_attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    queries: usize,
    keys: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    scale: f32,
) -> Result<(), MetalError> {
    const OP: &str = "attention_gqa_f32";
    if queries == 0 || keys == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(MetalError::shape(
            OP,
            format!(
                "queries, keys, num_heads, num_kv_heads, and head_dim must be positive, got queries={queries}, keys={keys}, num_heads={num_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
            ),
        ));
    }
    if !num_heads.is_multiple_of(num_kv_heads) {
        return Err(MetalError::shape(
            OP,
            format!("num_heads {num_heads} must be a multiple of num_kv_heads {num_kv_heads}"),
        ));
    }
    if causal && queries > keys {
        return Err(MetalError::shape(
            OP,
            format!("causal attention needs queries <= keys, got {queries} > {keys}"),
        ));
    }
    let group_size = num_heads / num_kv_heads;
    let query_rows = checked_product(OP, "queries * num_heads", queries, num_heads)?;
    let query_len = checked_product(OP, "query elements", query_rows, head_dim)?;
    let kv_heads_len = checked_product(OP, "keys * num_kv_heads", keys, num_kv_heads)?;
    let kv_len = checked_product(OP, "key/value elements", kv_heads_len, head_dim)?;
    let scores_len = checked_product(OP, "scores queries * num_heads * keys", query_rows, keys)?;
    if query.len() != query_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "query has {} elements, expected queries * num_heads * head_dim = {query_len}",
                query.len()
            ),
        ));
    }
    if key.len() != kv_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "key has {} elements, expected keys * num_kv_heads * head_dim = {kv_len}",
                key.len()
            ),
        ));
    }
    if value.len() != kv_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "value has {} elements, expected keys * num_kv_heads * head_dim = {kv_len}",
                value.len()
            ),
        ));
    }
    ensure_u32_len(OP, "n_queries", queries)?;
    ensure_u32_len(OP, "n_keys", keys)?;
    ensure_u32_len(OP, "n_heads", num_heads)?;
    ensure_u32_len(OP, "n_kv_heads", num_kv_heads)?;
    ensure_u32_len(OP, "group_size", group_size)?;
    ensure_u32_len(OP, "head_dim", head_dim)?;
    ensure_u32_len(OP, "query elements", query_len)?;
    ensure_u32_len(OP, "key/value elements", kv_len)?;
    ensure_u32_len(OP, "scores elements", scores_len)?;
    if !scale.is_finite() {
        return Err(MetalError::InvalidArgument {
            operation: OP,
            detail: format!("scale must be finite, got {scale}"),
        });
    }
    for input in [query, key, value] {
        if let Some(index) = input.iter().position(|value| !value.is_finite()) {
            return Err(MetalError::NonFiniteInput {
                operation: OP,
                index,
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_ggml_gemv(
    operation: &'static str,
    blocks: &[u8],
    rows: usize,
    cols: usize,
    vector: &[f32],
    block_bytes: usize,
    block_elements: usize,
) -> Result<usize, MetalError> {
    if rows == 0 || cols == 0 {
        return Err(MetalError::shape(
            operation,
            format!("rows and cols must be positive, got rows={rows}, cols={cols}"),
        ));
    }
    if !cols.is_multiple_of(block_elements) {
        return Err(MetalError::shape(
            operation,
            format!("cols {cols} must be a multiple of the block size {block_elements}"),
        ));
    }
    let blocks_per_row = cols / block_elements;
    let block_count = checked_product(
        operation,
        "blocks rows * blocks_per_row",
        rows,
        blocks_per_row,
    )?;
    let byte_len = checked_product(operation, "GGML block bytes", block_count, block_bytes)?;
    if blocks.len() != byte_len {
        return Err(MetalError::shape(
            operation,
            format!(
                "blocks has {} bytes, expected rows * blocks_per_row * {block_bytes} = {byte_len}",
                blocks.len()
            ),
        ));
    }
    if vector.len() != cols {
        return Err(MetalError::shape(
            operation,
            format!(
                "vector has {} elements, expected cols = {cols}",
                vector.len()
            ),
        ));
    }
    ensure_u32_len(operation, "rows", rows)?;
    ensure_u32_len(operation, "cols", cols)?;
    ensure_u32_len(operation, "blocks_per_row", blocks_per_row)?;
    ensure_u32_len(operation, "block bytes", byte_len)?;
    Ok(blocks_per_row)
}

#[allow(clippy::too_many_arguments)]
fn validate_ggml_gemm(
    operation: &'static str,
    blocks: &[u8],
    rows: usize,
    cols: usize,
    inputs: &[f32],
    tokens: usize,
    block_bytes: usize,
    block_elements: usize,
) -> Result<usize, MetalError> {
    if tokens == 0 {
        return Err(MetalError::shape(operation, "tokens must be positive"));
    }
    if rows == 0 || cols == 0 {
        return Err(MetalError::shape(
            operation,
            format!("rows and cols must be positive, got rows={rows}, cols={cols}"),
        ));
    }
    if !cols.is_multiple_of(block_elements) {
        return Err(MetalError::shape(
            operation,
            format!("cols {cols} must be a multiple of the block size {block_elements}"),
        ));
    }
    let blocks_per_row = cols / block_elements;
    let block_count = checked_product(
        operation,
        "blocks rows * blocks_per_row",
        rows,
        blocks_per_row,
    )?;
    let byte_len = checked_product(operation, "GGML block bytes", block_count, block_bytes)?;
    if blocks.len() != byte_len {
        return Err(MetalError::shape(
            operation,
            format!(
                "blocks has {} bytes, expected rows * blocks_per_row * {block_bytes} = {byte_len}",
                blocks.len()
            ),
        ));
    }
    let input_len = checked_product(operation, "input tokens * cols", tokens, cols)?;
    if inputs.len() != input_len {
        return Err(MetalError::shape(
            operation,
            format!(
                "inputs has {} elements, expected tokens * cols = {tokens} * {cols} = {input_len}",
                inputs.len()
            ),
        ));
    }
    let output_len = checked_product(operation, "output tokens * rows", tokens, rows)?;
    ensure_u32_len(operation, "tokens", tokens)?;
    ensure_u32_len(operation, "rows", rows)?;
    ensure_u32_len(operation, "cols", cols)?;
    ensure_u32_len(operation, "blocks_per_row", blocks_per_row)?;
    ensure_u32_len(operation, "block bytes", byte_len)?;
    ensure_u32_len(operation, "input elements", input_len)?;
    ensure_u32_len(operation, "output elements", output_len)?;
    Ok(output_len)
}

fn validate_norm_vector(
    operation: &'static str,
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), MetalError> {
    if input.is_empty() || weight.is_empty() {
        return Err(MetalError::shape(
            operation,
            "input and weight must be non-empty",
        ));
    }
    if input.len() != weight.len() {
        return Err(MetalError::shape(
            operation,
            format!(
                "input has {} elements, expected weight length {}",
                input.len(),
                weight.len()
            ),
        ));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(MetalError::InvalidArgument {
            operation,
            detail: format!("eps must be finite and positive, got {eps}"),
        });
    }
    ensure_u32_len(operation, "input", input.len())
}

fn validate_layer_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<(), MetalError> {
    const OP: &str = "layer_norm_f32";
    validate_norm_vector(OP, input, weight, eps)?;
    if bias.len() != weight.len() {
        return Err(MetalError::shape(
            OP,
            format!(
                "bias has {} elements, expected weight length {}",
                bias.len(),
                weight.len()
            ),
        ));
    }
    ensure_u32_len(OP, "bias", bias.len())
}

fn validate_silu(input: &[f32]) -> Result<(), MetalError> {
    const OP: &str = "silu_f32";
    if input.is_empty() {
        return Err(MetalError::shape(OP, "input must be non-empty"));
    }
    ensure_u32_len(OP, "input", input.len())
}

fn validate_rope(
    input: &[f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    base: f32,
    start_position: usize,
) -> Result<usize, MetalError> {
    const OP: &str = "rope_f32";
    if num_heads == 0 || head_dim == 0 || rotary_dim == 0 {
        return Err(MetalError::shape(
            OP,
            format!(
                "num_heads, head_dim, and rotary_dim must be positive, got {num_heads}, {head_dim}, {rotary_dim}"
            ),
        ));
    }
    if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(MetalError::shape(
            OP,
            format!("rotary_dim {rotary_dim} must be even and <= head_dim {head_dim}"),
        ));
    }
    if !base.is_finite() || base <= 0.0 {
        return Err(MetalError::InvalidArgument {
            operation: OP,
            detail: format!("base must be finite and positive, got {base}"),
        });
    }
    let per_token = checked_product(OP, "num_heads * head_dim", num_heads, head_dim)?;
    if input.is_empty() || !input.len().is_multiple_of(per_token) {
        return Err(MetalError::shape(
            OP,
            format!(
                "input length {} must be a positive multiple of num_heads * head_dim = {per_token}",
                input.len()
            ),
        ));
    }
    let seq_len = input.len() / per_token;
    let last_position = start_position
        .checked_add(seq_len - 1)
        .ok_or_else(|| MetalError::shape(OP, "start_position + seq_len overflows usize"))?;
    ensure_u32_len(OP, "last position", last_position)?;
    ensure_u32_len(OP, "num_heads", num_heads)?;
    ensure_u32_len(OP, "head_dim", head_dim)?;
    ensure_u32_len(OP, "rotary_dim", rotary_dim)?;
    ensure_u32_len(OP, "input", input.len())?;
    let pairs_per_head = rotary_dim / 2;
    let total_pairs = checked_product(OP, "seq_len * num_heads", seq_len, num_heads)
        .and_then(|heads| checked_product(OP, "total pairs", heads, pairs_per_head))?;
    ensure_u32_len(OP, "total pairs", total_pairs)?;
    Ok(total_pairs)
}

fn validate_silu_mul(gate: &[f32], up: &[f32]) -> Result<(), MetalError> {
    const OP: &str = "silu_mul_f32";
    if gate.is_empty() {
        return Err(MetalError::shape(OP, "inputs must be non-empty"));
    }
    if gate.len() != up.len() {
        return Err(MetalError::shape(
            OP,
            format!(
                "length mismatch: gate has {} elements, up has {}",
                gate.len(),
                up.len()
            ),
        ));
    }
    ensure_u32_len(OP, "inputs", gate.len())
}

fn validate_attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    queries: usize,
    keys: usize,
    head_dim: usize,
    scale: f32,
) -> Result<(), MetalError> {
    const OP: &str = "attention_f32";
    if queries == 0 || keys == 0 || head_dim == 0 {
        return Err(MetalError::shape(
            OP,
            format!(
                "queries, keys, and head_dim must be positive, got queries={queries}, keys={keys}, head_dim={head_dim}"
            ),
        ));
    }
    let query_len = checked_product(OP, "query queries * head_dim", queries, head_dim)?;
    let key_len = checked_product(OP, "key keys * head_dim", keys, head_dim)?;
    let value_len = checked_product(OP, "value keys * head_dim", keys, head_dim)?;
    let scores_len = checked_product(OP, "scores queries * keys", queries, keys)?;
    if query.len() != query_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "query has {} elements, expected queries * head_dim = {query_len}",
                query.len()
            ),
        ));
    }
    if key.len() != key_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "key has {} elements, expected keys * head_dim = {key_len}",
                key.len()
            ),
        ));
    }
    if value.len() != value_len {
        return Err(MetalError::shape(
            OP,
            format!(
                "value has {} elements, expected keys * head_dim = {value_len}",
                value.len()
            ),
        ));
    }
    ensure_u32_len(OP, "n_queries", queries)?;
    ensure_u32_len(OP, "n_keys", keys)?;
    ensure_u32_len(OP, "head_dim", head_dim)?;
    ensure_u32_len(OP, "query elements", query_len)?;
    ensure_u32_len(OP, "key elements", key_len)?;
    ensure_u32_len(OP, "value elements", value_len)?;
    ensure_u32_len(OP, "scores elements", scores_len)?;
    if !scale.is_finite() {
        return Err(MetalError::InvalidArgument {
            operation: OP,
            detail: format!("scale must be finite, got {scale}"),
        });
    }
    for input in [query, key, value] {
        if let Some(index) = input.iter().position(|value| !value.is_finite()) {
            return Err(MetalError::NonFiniteInput {
                operation: OP,
                index,
            });
        }
    }
    Ok(())
}

fn ensure_u32_len(operation: &'static str, what: &str, len: usize) -> Result<(), MetalError> {
    if len > u32::MAX as usize {
        Err(MetalError::shape(
            operation,
            format!("{what} has {len} elements; kernel indexing is limited to u32::MAX elements"),
        ))
    } else {
        Ok(())
    }
}

fn checked_product(
    operation: &'static str,
    what: &str,
    left: usize,
    right: usize,
) -> Result<usize, MetalError> {
    left.checked_mul(right).ok_or_else(|| {
        MetalError::shape(
            operation,
            format!("{what} ({left} * {right}) overflows usize"),
        )
    })
}

/// Scalar CPU fallback and numeric reference implementations. These mirror the
/// GPU kernels' accumulation order and are always compiled, on every target.
mod cpu {
    use crate::tensors::{bf16_to_f32, dequantize_block, f16_to_f32, DType};

    pub(super) fn vector_add(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(left, right)| left + right).collect()
    }

    pub(super) fn gemv_f32(matrix: &[f32], rows: usize, cols: usize, vector: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let row_values = &matrix[row * cols..(row + 1) * cols];
            let mut acc = 0.0f32;
            for (value, weight) in row_values.iter().zip(vector) {
                acc += value * weight;
            }
            out.push(acc);
        }
        out
    }

    pub(super) fn matmul_f32(
        lhs: &[f32],
        rows: usize,
        inner: usize,
        rhs: &[f32],
        cols: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        for row in 0..rows {
            let lhs_row = &lhs[row * inner..(row + 1) * inner];
            let out_row = &mut out[row * cols..(row + 1) * cols];
            for (col, slot) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (k, lhs_value) in lhs_row.iter().enumerate() {
                    acc += lhs_value * rhs[k * cols + col];
                }
                *slot = acc;
            }
        }
        out
    }

    pub(super) fn softmax_f32(input: &[f32]) -> Vec<f32> {
        let max_value = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = input
            .iter()
            .map(|value| (value - max_value).exp())
            .collect();
        let sum: f32 = exps.iter().sum();
        exps.iter().map(|value| value / sum).collect()
    }

    pub(super) fn block_dequantize_f32(
        values: &[f32],
        scales: &[f32],
        block_size: usize,
    ) -> Vec<f32> {
        values
            .iter()
            .enumerate()
            .map(|(index, value)| value * scales[index / block_size])
            .collect()
    }

    pub(super) fn block_scaled_gemv_f32(
        matrix: &[f32],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        vector: &[f32],
    ) -> Vec<f32> {
        let blocks_per_row = cols / block_size;
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let row_base = row * cols;
            let scale_base = row * blocks_per_row;
            let mut acc = 0.0f32;
            for col in 0..cols {
                let block = col / block_size;
                acc += (matrix[row_base + col] * scales[scale_base + block]) * vector[col];
            }
            out.push(acc);
        }
        out
    }

    pub(super) fn silu_mul_f32(gate: &[f32], up: &[f32]) -> Vec<f32> {
        gate.iter()
            .zip(up)
            .map(|(&x, &u)| (x / (1.0f32 + (-x).exp())) * u)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_f32(
        query: &[f32],
        key: &[f32],
        value: &[f32],
        queries: usize,
        keys: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; queries * head_dim];
        let mut scores = vec![0.0f32; keys];
        for q in 0..queries {
            let q_row = &query[q * head_dim..(q + 1) * head_dim];
            let mut max_score = f32::NEG_INFINITY;
            for (k, score_slot) in scores.iter_mut().enumerate() {
                if causal && k > q {
                    *score_slot = f32::NEG_INFINITY;
                    continue;
                }
                let k_row = &key[k * head_dim..(k + 1) * head_dim];
                let mut dot = 0.0f32;
                for (q_value, k_value) in q_row.iter().zip(k_row) {
                    dot += q_value * k_value;
                }
                let score = dot * scale;
                *score_slot = score;
                if score > max_score {
                    max_score = score;
                }
            }
            let mut sum = 0.0f32;
            for score in &mut scores {
                let exp = (*score - max_score).exp();
                *score = exp;
                sum += exp;
            }
            let inv_sum = 1.0f32 / sum;
            for score in &mut scores {
                *score *= inv_sum;
            }
            let out_row = &mut out[q * head_dim..(q + 1) * head_dim];
            for (d, slot) in out_row.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (k, &score) in scores.iter().enumerate() {
                    acc += score * value[k * head_dim + d];
                }
                *slot = acc;
            }
        }
        out
    }

    pub(super) fn gemv_f16_block_scaled_f32(
        matrix: &[u16],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        vector: &[f32],
    ) -> Vec<f32> {
        let blocks_per_row = cols / block_size;
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let row_base = row * cols;
            let scale_base = row * blocks_per_row;
            let mut acc = 0.0f32;
            for col in 0..cols {
                let block = col / block_size;
                let value = f16_to_f32(matrix[row_base + col]);
                acc += (value * scales[scale_base + block]) * vector[col];
            }
            out.push(acc);
        }
        out
    }

    pub(super) fn gemv_bf16_block_scaled_f32(
        matrix: &[u16],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        vector: &[f32],
    ) -> Vec<f32> {
        let blocks_per_row = cols / block_size;
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let row_base = row * cols;
            let scale_base = row * blocks_per_row;
            let mut acc = 0.0f32;
            for col in 0..cols {
                let block = col / block_size;
                let value = bf16_to_f32(matrix[row_base + col]);
                acc += (value * scales[scale_base + block]) * vector[col];
            }
            out.push(acc);
        }
        out
    }

    pub(super) fn q8_0_gemv_f32(
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Vec<f32> {
        let blocks_per_row = cols / 32;
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let row_block_base = row * blocks_per_row;
            let mut acc = 0.0f32;
            for block_index in 0..blocks_per_row {
                let block_start = (row_block_base + block_index) * 34;
                let block = &blocks[block_start..block_start + 34];
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let vector_base = block_index * 32;
                for j in 0..32 {
                    let q = block[2 + j] as i8 as f32;
                    acc += (q * scale) * vector[vector_base + j];
                }
            }
            out.push(acc);
        }
        out
    }

    /// Reference fused GGML dequantize + GEMV. Decoding goes through
    /// `tensors::dequantize_block`, so the block layout and dequantized values
    /// are exactly the crate's existing GGML codec results; accumulation is
    /// ascending column order over the decoded block.
    pub(super) fn ggml_gemv_f32(
        dtype: DType,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Vec<f32> {
        let block_elements = dtype.block_elements();
        let block_bytes = dtype.block_bytes();
        let blocks_per_row = cols / block_elements;
        let mut decoded = vec![0.0f32; block_elements];
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let row_block_base = row * blocks_per_row;
            let mut acc = 0.0f32;
            for block_index in 0..blocks_per_row {
                let block_start = (row_block_base + block_index) * block_bytes;
                let block = &blocks[block_start..block_start + block_bytes];
                dequantize_block(dtype, block, &mut decoded)
                    .expect("validated GGML block size and element count");
                let vector_base = block_index * block_elements;
                for (value, weight) in decoded
                    .iter()
                    .zip(&vector[vector_base..vector_base + block_elements])
                {
                    acc += value * weight;
                }
            }
            out.push(acc);
        }
        out
    }

    pub(super) fn ggml_gemm_f32(
        dtype: DType,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        inputs: &[f32],
        tokens: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(tokens * rows);
        for token in 0..tokens {
            let start = token * cols;
            out.extend(ggml_gemv_f32(
                dtype,
                blocks,
                rows,
                cols,
                &inputs[start..start + cols],
            ));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_gqa_f32(
        query: &[f32],
        key: &[f32],
        value: &[f32],
        queries: usize,
        keys: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Vec<f32> {
        let group_size = num_heads / num_kv_heads;
        let mut out = vec![0.0f32; queries * num_heads * head_dim];
        let mut scores = vec![0.0f32; keys];
        for q in 0..queries {
            let allowed = if causal {
                (keys - queries) + q + 1
            } else {
                keys
            };
            for head in 0..num_heads {
                let kv_head = head / group_size;
                let query_row = q * num_heads + head;
                let q_row = &query[query_row * head_dim..(query_row + 1) * head_dim];
                scores.fill(0.0);
                let mut max_score = f32::NEG_INFINITY;
                for (k, score_slot) in scores.iter_mut().enumerate().take(allowed) {
                    let key_row = k * num_kv_heads + kv_head;
                    let k_row = &key[key_row * head_dim..(key_row + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for (q_value, k_value) in q_row.iter().zip(k_row) {
                        dot += q_value * k_value;
                    }
                    let score = dot * scale;
                    *score_slot = score;
                    if score > max_score {
                        max_score = score;
                    }
                }
                let mut sum = 0.0f32;
                for score in scores.iter_mut().take(allowed) {
                    let exp = (*score - max_score).exp();
                    *score = exp;
                    sum += exp;
                }
                let inv_sum = 1.0f32 / sum;
                for score in scores.iter_mut().take(allowed) {
                    *score *= inv_sum;
                }
                let out_row = &mut out[query_row * head_dim..(query_row + 1) * head_dim];
                for (d, slot) in out_row.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for (k, &score) in scores.iter().enumerate() {
                        acc += score * value[(k * num_kv_heads + kv_head) * head_dim + d];
                    }
                    *slot = acc;
                }
            }
        }
        out
    }

    pub(super) fn rms_norm_f32(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let mut sum_sq = 0.0f32;
        for &value in input {
            sum_sq += value * value;
        }
        let inv_rms = 1.0 / (sum_sq / input.len() as f32 + eps).sqrt();
        input
            .iter()
            .zip(weight)
            .map(|(&value, &scale)| value * inv_rms * scale)
            .collect()
    }

    pub(super) fn layer_norm_f32(
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        eps: f32,
    ) -> Vec<f32> {
        let n = input.len() as f32;
        let mut sum = 0.0f32;
        for &value in input {
            sum += value;
        }
        let mean = sum / n;
        let mut sum_sq_dev = 0.0f32;
        for &value in input {
            let delta = value - mean;
            sum_sq_dev += delta * delta;
        }
        let inv_std = 1.0 / (sum_sq_dev / n + eps).sqrt();
        input
            .iter()
            .zip(weight)
            .zip(bias)
            .map(|((&value, &scale), &offset)| (value - mean) * inv_std * scale + offset)
            .collect()
    }

    pub(super) fn silu_f32(input: &[f32]) -> Vec<f32> {
        input
            .iter()
            .map(|&value| value / (1.0f32 + (-value).exp()))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rope_f32(
        input: &[f32],
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        base: f32,
        start_position: usize,
        adjacent: bool,
    ) -> Vec<f32> {
        let mut out = input.to_vec();
        let half = rotary_dim / 2;
        let seq_len = input.len() / (num_heads * head_dim);
        for seq in 0..seq_len {
            let position = start_position + seq;
            for head in 0..num_heads {
                let base_index = (seq * num_heads + head) * head_dim;
                for pair in 0..half {
                    let (i, j) = if adjacent {
                        (2 * pair, 2 * pair + 1)
                    } else {
                        (pair, pair + half)
                    };
                    let exponent = -2.0f32 * pair as f32 / rotary_dim as f32;
                    let angle = position as f32 * base.powf(exponent);
                    let (sin, cos) = angle.sin_cos();
                    let x_i = out[base_index + i];
                    let x_j = out[base_index + j];
                    out[base_index + i] = x_i * cos - x_j * sin;
                    out[base_index + j] = x_i * sin + x_j * cos;
                }
            }
        }
        out
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::*;
    use metal::{
        Buffer, CommandBufferRef, CommandQueue, CompileOptions, ComputePipelineState, Device,
        Library, MTLCommandBufferStatus, MTLResourceOptions, MTLSize,
    };
    use std::mem::size_of;

    /// An open Apple Metal device with the runtime-compiled kernels ready to run.
    ///
    /// Obtaining one compiles [`MSL_SOURCE`] and creates the compute pipelines;
    /// keep it alive to avoid recompiling the MSL on every call.
    pub struct MetalDevice {
        device: Device,
        queue: CommandQueue,
        vector_add_pipeline: ComputePipelineState,
        gemv_pipeline: ComputePipelineState,
        gemv_vec4_pipeline: ComputePipelineState,
        matmul_pipeline: ComputePipelineState,
        matmul_tiled_pipeline: ComputePipelineState,
        softmax_pipeline: ComputePipelineState,
        block_dequantize_pipeline: ComputePipelineState,
        block_scaled_gemv_pipeline: ComputePipelineState,
        silu_mul_pipeline: ComputePipelineState,
        attention_scores_pipeline: ComputePipelineState,
        attention_weighted_pipeline: ComputePipelineState,
        f16_block_gemv_pipeline: ComputePipelineState,
        bf16_block_gemv_pipeline: ComputePipelineState,
        q8_0_gemv_pipeline: ComputePipelineState,
        q4_0_gemv_pipeline: ComputePipelineState,
        q4_1_gemv_pipeline: ComputePipelineState,
        q4_k_gemv_pipeline: ComputePipelineState,
        q6_k_gemv_pipeline: ComputePipelineState,
        q4_0_gemm_pipeline: ComputePipelineState,
        q4_1_gemm_pipeline: ComputePipelineState,
        q4_k_gemm_pipeline: ComputePipelineState,
        q6_k_gemm_pipeline: ComputePipelineState,
        q8_0_gemm_pipeline: ComputePipelineState,
        rms_norm_pipeline: ComputePipelineState,
        layer_norm_pipeline: ComputePipelineState,
        rope_pipeline: ComputePipelineState,
        silu_pipeline: ComputePipelineState,
        gqa_scores_pipeline: ComputePipelineState,
        gqa_weighted_pipeline: ComputePipelineState,
    }

    impl fmt::Debug for MetalDevice {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("MetalDevice")
                .field("name", &self.device.name())
                .field("max_buffer_length", &self.device.max_buffer_length())
                .finish()
        }
    }

    fn pipeline_for(
        device: &Device,
        library: &Library,
        kernel: &'static str,
    ) -> Result<ComputePipelineState, MetalError> {
        let function = library
            .get_function(kernel, None)
            .map_err(|detail| MetalError::MissingKernel { kernel, detail })?;
        device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|detail| MetalError::Pipeline { kernel, detail })
    }

    fn ceil_div(work_items: u64, group: u64) -> u64 {
        work_items.div_ceil(group)
    }

    impl MetalDevice {
        /// Open the system-default Metal device, compile [`MSL_SOURCE`] at
        /// runtime, and create all compute pipelines.
        ///
        /// Fails with [`MetalError::NoDevice`] when no Metal device exists,
        /// [`MetalError::ShaderCompile`] when MSL compilation fails, and
        /// [`MetalError::MissingKernel`] / [`MetalError::Pipeline`] when a
        /// kernel or pipeline cannot be created.
        pub fn new() -> Result<Self, MetalError> {
            let device = Device::system_default().ok_or(MetalError::NoDevice)?;
            let options = CompileOptions::new();
            // Keep float evaluation and exp() close to IEEE-754 so the GPU
            // results stay within the documented tolerance of the CPU reference.
            options.set_fast_math_enabled(false);
            let library = device
                .new_library_with_source(MSL_SOURCE, &options)
                .map_err(|detail| MetalError::ShaderCompile { detail })?;
            let vector_add_pipeline = pipeline_for(&device, &library, KERNEL_VECTOR_ADD)?;
            let gemv_pipeline = pipeline_for(&device, &library, KERNEL_GEMV_F32)?;
            let gemv_vec4_pipeline = pipeline_for(&device, &library, KERNEL_GEMV_F32_VEC4)?;
            let matmul_pipeline = pipeline_for(&device, &library, KERNEL_MATMUL_F32)?;
            let matmul_tiled_pipeline = pipeline_for(&device, &library, KERNEL_MATMUL_F32_TILED)?;
            let softmax_pipeline = pipeline_for(&device, &library, KERNEL_SOFTMAX_F32)?;
            let block_dequantize_pipeline =
                pipeline_for(&device, &library, KERNEL_BLOCK_DEQUANTIZE_F32)?;
            let block_scaled_gemv_pipeline =
                pipeline_for(&device, &library, KERNEL_BLOCK_SCALED_GEMV_F32)?;
            let silu_mul_pipeline = pipeline_for(&device, &library, KERNEL_SILU_MUL_F32)?;
            let attention_scores_pipeline =
                pipeline_for(&device, &library, KERNEL_ATTENTION_SCORES_SOFTMAX)?;
            let attention_weighted_pipeline =
                pipeline_for(&device, &library, KERNEL_ATTENTION_WEIGHTED_SUM)?;
            let f16_block_gemv_pipeline =
                pipeline_for(&device, &library, KERNEL_GEMV_F16_BLOCK_SCALED_F32)?;
            let bf16_block_gemv_pipeline =
                pipeline_for(&device, &library, KERNEL_GEMV_BF16_BLOCK_SCALED_F32)?;
            let q8_0_gemv_pipeline = pipeline_for(&device, &library, KERNEL_Q8_0_GEMV_F32)?;
            let q4_0_gemv_pipeline = pipeline_for(&device, &library, KERNEL_Q4_0_GEMV_F32)?;
            let q4_1_gemv_pipeline = pipeline_for(&device, &library, KERNEL_Q4_1_GEMV_F32)?;
            let q4_k_gemv_pipeline = pipeline_for(&device, &library, KERNEL_Q4_K_GEMV_F32)?;
            let q6_k_gemv_pipeline = pipeline_for(&device, &library, KERNEL_Q6_K_GEMV_F32)?;
            let q4_0_gemm_pipeline = pipeline_for(&device, &library, KERNEL_Q4_0_GEMM_F32)?;
            let q4_1_gemm_pipeline = pipeline_for(&device, &library, KERNEL_Q4_1_GEMM_F32)?;
            let q4_k_gemm_pipeline = pipeline_for(&device, &library, KERNEL_Q4_K_GEMM_F32)?;
            let q6_k_gemm_pipeline = pipeline_for(&device, &library, KERNEL_Q6_K_GEMM_F32)?;
            let q8_0_gemm_pipeline = pipeline_for(&device, &library, KERNEL_Q8_0_GEMM_F32)?;
            let rms_norm_pipeline = pipeline_for(&device, &library, KERNEL_RMS_NORM_F32)?;
            let layer_norm_pipeline = pipeline_for(&device, &library, KERNEL_LAYER_NORM_F32)?;
            let rope_pipeline = pipeline_for(&device, &library, KERNEL_ROPE_F32)?;
            let silu_pipeline = pipeline_for(&device, &library, KERNEL_SILU_F32)?;
            let gqa_scores_pipeline = pipeline_for(&device, &library, KERNEL_GQA_SCORES_SOFTMAX)?;
            let gqa_weighted_pipeline = pipeline_for(&device, &library, KERNEL_GQA_WEIGHTED_SUM)?;
            let queue = device.new_command_queue();
            Ok(Self {
                device,
                queue,
                vector_add_pipeline,
                gemv_pipeline,
                gemv_vec4_pipeline,
                matmul_pipeline,
                matmul_tiled_pipeline,
                softmax_pipeline,
                block_dequantize_pipeline,
                block_scaled_gemv_pipeline,
                silu_mul_pipeline,
                attention_scores_pipeline,
                attention_weighted_pipeline,
                f16_block_gemv_pipeline,
                bf16_block_gemv_pipeline,
                q8_0_gemv_pipeline,
                q4_0_gemv_pipeline,
                q4_1_gemv_pipeline,
                q4_k_gemv_pipeline,
                q6_k_gemv_pipeline,
                q4_0_gemm_pipeline,
                q4_1_gemm_pipeline,
                q4_k_gemm_pipeline,
                q6_k_gemm_pipeline,
                q8_0_gemm_pipeline,
                rms_norm_pipeline,
                layer_norm_pipeline,
                rope_pipeline,
                silu_pipeline,
                gqa_scores_pipeline,
                gqa_weighted_pipeline,
            })
        }

        /// Metadata for the open device (name and limits).
        pub fn info(&self) -> MetalDeviceInfo {
            MetalDeviceInfo {
                name: self.device.name().to_string(),
                max_buffer_length: self.device.max_buffer_length(),
                max_threads_per_threadgroup: self.device.max_threads_per_threadgroup().width,
            }
        }

        /// Element-wise F32 add on the GPU. `a` and `b` must be non-empty and
        /// the same length.
        pub fn vector_add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, MetalError> {
            validate_vector_add(a, b)?;
            self.vector_add_validated(a, b)
        }

        /// F32 matrix-vector product on the GPU. `matrix` is row-major
        /// `rows x cols`; `vector.len()` must equal `cols`.
        pub fn gemv_f32(
            &self,
            matrix: &[f32],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            validate_gemv(matrix, rows, cols, vector)?;
            self.gemv_validated(matrix, rows, cols, vector)
        }

        /// F32 matrix-matrix product on the GPU. `lhs` is row-major
        /// `rows x inner`, `rhs` is row-major `inner x cols`, and the result is
        /// row-major `rows x cols`.
        pub fn matmul_f32(
            &self,
            lhs: &[f32],
            rows: usize,
            inner: usize,
            rhs: &[f32],
            cols: usize,
        ) -> Result<Vec<f32>, MetalError> {
            validate_matmul(lhs, rows, inner, rhs, cols)?;
            self.matmul_validated(lhs, rows, inner, rhs, cols)
        }

        /// Numerically stable F32 softmax on the GPU over one non-empty,
        /// all-finite vector.
        pub fn softmax_f32(&self, input: &[f32]) -> Result<Vec<f32>, MetalError> {
            validate_softmax(input)?;
            self.softmax_validated(input)
        }

        /// Decode blocks of F32 values with a per-block F32 scale on the GPU:
        /// `out[i] = values[i] * scales[i / block_size]`.
        ///
        /// `values.len()` must be non-empty and an exact multiple of
        /// `block_size`; `scales.len()` must equal `values.len() / block_size`.
        pub fn block_dequantize_f32(
            &self,
            values: &[f32],
            scales: &[f32],
            block_size: usize,
        ) -> Result<Vec<f32>, MetalError> {
            validate_block_dequantize(values, scales, block_size)?;
            self.block_dequantize_validated(values, scales, block_size)
        }

        /// Fused block-scaled F32 GEMV on the GPU.
        ///
        /// `matrix` is row-major `rows x cols`; every row has
        /// `blocks_per_row = cols / block_size` consecutive blocks and
        /// `scales.len() == rows * blocks_per_row`. The decoded value is
        /// `matrix[row, c] * scales[row, c / block_size]`, dotted with
        /// `vector` in ascending column order. `cols` must be a positive
        /// multiple of `block_size`.
        #[allow(clippy::too_many_arguments)]
        pub fn block_scaled_gemv_f32(
            &self,
            matrix: &[f32],
            scales: &[f32],
            rows: usize,
            cols: usize,
            block_size: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            validate_block_scaled_gemv(matrix, scales, rows, cols, block_size, vector)?;
            self.block_scaled_gemv_validated(matrix, scales, rows, cols, block_size, vector)
        }

        /// Fused SiLU-multiply on the GPU: `silu(gate[i]) * up[i]` with
        /// `silu(x) = x / (1 + exp(-x))`. Inputs must be non-empty and equally
        /// long.
        pub fn silu_mul_f32(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, MetalError> {
            validate_silu_mul(gate, up)?;
            self.silu_mul_validated(gate, up)
        }

        /// Single-head scaled dot-product attention on the GPU.
        ///
        /// `query` is `[queries, head_dim]`, `key` and `value` are
        /// `[keys, head_dim]`, and the result is `[queries, head_dim]`. Scores
        /// are `dot(query[q], key[k]) * scale`, softmax-normalized per query;
        /// with `causal = true`, keys with `k > q` are masked out. Inputs must
        /// be finite; `scale` must be finite. Two kernels run in one command
        /// buffer (scores + softmax into a temporary scores buffer, then the
        /// weighted sum).
        #[allow(clippy::too_many_arguments)]
        pub fn attention_f32(
            &self,
            query: &[f32],
            key: &[f32],
            value: &[f32],
            queries: usize,
            keys: usize,
            head_dim: usize,
            causal: bool,
            scale: f32,
        ) -> Result<Vec<f32>, MetalError> {
            validate_attention(query, key, value, queries, keys, head_dim, scale)?;
            self.attention_validated(query, key, value, queries, keys, head_dim, causal, scale)
        }

        /// F16 block-scaled F32 GEMV on the GPU.
        ///
        /// `matrix` holds row-major little-endian IEEE binary16 bits `rows x
        /// cols` (`u16` per element), decoded with the same rules as
        /// `tensors::f16_to_f32`. Each row has `cols / block_size` consecutive
        /// blocks with one F32 scale per block; the fused accumulation is
        /// `decoded(value) * scales[row, c / block_size]` dotted with `vector`.
        #[allow(clippy::too_many_arguments)]
        pub fn gemv_f16_block_scaled_f32(
            &self,
            matrix: &[u16],
            scales: &[f32],
            rows: usize,
            cols: usize,
            block_size: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            validate_f16_bf16_block_scaled(
                "gemv_f16_block_scaled_f32",
                matrix,
                scales,
                rows,
                cols,
                block_size,
                vector,
            )?;
            self.gemv_f16_block_scaled_validated(matrix, scales, rows, cols, block_size, vector)
        }

        /// BF16 block-scaled F32 GEMV on the GPU.
        ///
        /// `matrix` holds row-major little-endian bfloat16 bits `rows x cols`
        /// (`u16` per element), decoded with the same rules as
        /// `tensors::bf16_to_f32`; per-block F32 scales apply as in
        /// [`MetalDevice::gemv_f16_block_scaled_f32`].
        #[allow(clippy::too_many_arguments)]
        pub fn gemv_bf16_block_scaled_f32(
            &self,
            matrix: &[u16],
            scales: &[f32],
            rows: usize,
            cols: usize,
            block_size: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            validate_f16_bf16_block_scaled(
                "gemv_bf16_block_scaled_f32",
                matrix,
                scales,
                rows,
                cols,
                block_size,
                vector,
            )?;
            self.gemv_bf16_block_scaled_validated(matrix, scales, rows, cols, block_size, vector)
        }

        /// Native GGML Q8_0 fused dequantize + GEMV on the GPU.
        ///
        /// `blocks` is a sequence of 34-byte Q8_0 blocks (2-byte little-endian
        /// F16 scale followed by 32 signed `i8` quants, matching
        /// `tensors::dequantize_block`'s `Q8_0` layout). `cols` must be a
        /// positive multiple of 32; there are `rows * (cols / 32)` blocks and
        /// `vector.len() == cols`.
        pub fn q8_0_gemv_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            validate_q8_0_gemv(blocks, rows, cols, vector)?;
            self.q8_0_gemv_validated(blocks, rows, cols, vector)
        }

        /// Native GGML Q4_0 fused dequantize + GEMV on the GPU.
        ///
        /// `blocks` uses the 18-byte Q4_0 layout from
        /// `tensors::dequantize_block`: 32 values per block (F16 `d`, then 16
        /// nibble bytes; low nibbles are elements `0..16`, high nibbles are
        /// elements `16..32`). `cols` must be a positive multiple of 32 and
        /// `blocks.len() == rows * (cols / 32) * 18`.
        pub fn q4_0_gemv_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            validate_ggml_gemv("q4_0_gemv_f32", blocks, rows, cols, vector, 18, 32)?;
            self.q4_0_gemv_validated(blocks, rows, cols, vector)
        }

        /// Native GGML Q4_1 fused dequantize + GEMV on the GPU.
        ///
        /// `blocks` uses the 20-byte Q4_1 layout from
        /// `tensors::dequantize_block`: F16 `d`, F16 `m`, then 16 nibble bytes
        /// (`nibble * d + m`, low nibbles then high nibbles). `cols` must be a
        /// positive multiple of 32 and `blocks.len() == rows * (cols / 32) * 20`.
        pub fn q4_1_gemv_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            validate_ggml_gemv("q4_1_gemv_f32", blocks, rows, cols, vector, 20, 32)?;
            self.q4_1_gemv_validated(blocks, rows, cols, vector)
        }

        /// Native GGML Q4_K fused dequantize + GEMV on the GPU.
        ///
        /// `blocks` uses the 144-byte Q4_K layout from
        /// `tensors::dequantize_block`: F16 `d`, F16 `dmin`, 12 scale/min
        /// bytes, 128 packed nibble bytes, 256 elements per block. `cols` must
        /// be a positive multiple of 256 and `blocks.len() == rows * (cols / 256) * 144`.
        pub fn q4_k_gemv_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            validate_ggml_gemv("q4_k_gemv_f32", blocks, rows, cols, vector, 144, 256)?;
            self.q4_k_gemv_validated(blocks, rows, cols, vector)
        }

        /// Native GGML Q6_K fused dequantize + GEMV on the GPU.
        ///
        /// `blocks` uses the 210-byte Q6_K layout from
        /// `tensors::dequantize_block`: 128 `ql`, 64 `qh`, 16 signed scale
        /// bytes, F16 `d`, 256 elements per block. `cols` must be a positive
        /// multiple of 256 and `blocks.len() == rows * (cols / 256) * 210`.
        pub fn q6_k_gemv_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            validate_ggml_gemv("q6_k_gemv_f32", blocks, rows, cols, vector, 210, 256)?;
            self.q6_k_gemv_validated(blocks, rows, cols, vector)
        }

        /// Batched GGML Q4_0 fused dequantize + GEMM for `tokens` rows.
        ///
        /// `inputs` is row-major `[tokens, cols]`; the output is row-major
        /// `[tokens, rows]`. One upload of the raw Q4_0 blocks is reused for all
        /// tokens in a single GPU dispatch.
        pub fn q4_0_gemm_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            inputs: &[f32],
            tokens: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let output_len =
                validate_ggml_gemm("q4_0_gemm_f32", blocks, rows, cols, inputs, tokens, 18, 32)?;
            self.ggml_gemm_validated(
                "q4_0_gemm_f32",
                &self.q4_0_gemm_pipeline,
                blocks,
                rows,
                cols,
                inputs,
                tokens,
                32,
                output_len,
            )
        }

        /// Batched GGML Q4_1 fused dequantize + GEMM (`inputs` `[tokens, cols]`,
        /// output `[tokens, rows]`, raw blocks uploaded once per call).
        pub fn q4_1_gemm_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            inputs: &[f32],
            tokens: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let output_len =
                validate_ggml_gemm("q4_1_gemm_f32", blocks, rows, cols, inputs, tokens, 20, 32)?;
            self.ggml_gemm_validated(
                "q4_1_gemm_f32",
                &self.q4_1_gemm_pipeline,
                blocks,
                rows,
                cols,
                inputs,
                tokens,
                32,
                output_len,
            )
        }

        /// Batched GGML Q4_K fused dequantize + GEMM (`inputs` `[tokens, cols]`,
        /// output `[tokens, rows]`, raw blocks uploaded once per call).
        #[allow(clippy::too_many_arguments)]
        pub fn q4_k_gemm_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            inputs: &[f32],
            tokens: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let output_len = validate_ggml_gemm(
                "q4_k_gemm_f32",
                blocks,
                rows,
                cols,
                inputs,
                tokens,
                144,
                256,
            )?;
            self.ggml_gemm_validated(
                "q4_k_gemm_f32",
                &self.q4_k_gemm_pipeline,
                blocks,
                rows,
                cols,
                inputs,
                tokens,
                256,
                output_len,
            )
        }

        /// Batched GGML Q6_K fused dequantize + GEMM (`inputs` `[tokens, cols]`,
        /// output `[tokens, rows]`, raw blocks uploaded once per call).
        #[allow(clippy::too_many_arguments)]
        pub fn q6_k_gemm_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            inputs: &[f32],
            tokens: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let output_len = validate_ggml_gemm(
                "q6_k_gemm_f32",
                blocks,
                rows,
                cols,
                inputs,
                tokens,
                210,
                256,
            )?;
            self.ggml_gemm_validated(
                "q6_k_gemm_f32",
                &self.q6_k_gemm_pipeline,
                blocks,
                rows,
                cols,
                inputs,
                tokens,
                256,
                output_len,
            )
        }

        /// Batched GGML Q8_0 fused dequantize + GEMM (`inputs` `[tokens, cols]`,
        /// output `[tokens, rows]`, raw blocks uploaded once per call).
        pub fn q8_0_gemm_f32(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            inputs: &[f32],
            tokens: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let output_len =
                validate_ggml_gemm("q8_0_gemm_f32", blocks, rows, cols, inputs, tokens, 34, 32)?;
            self.ggml_gemm_validated(
                "q8_0_gemm_f32",
                &self.q8_0_gemm_pipeline,
                blocks,
                rows,
                cols,
                inputs,
                tokens,
                32,
                output_len,
            )
        }

        /// Fused RMSNorm on the GPU: `x * weight / sqrt(mean(x^2) + eps)`.
        ///
        /// One threadgroup (up to 256 threads, power-of-two) normalizes one
        /// non-empty vector; input and weight must have equal length and `eps`
        /// must be finite and positive.
        pub fn rms_norm_f32(
            &self,
            input: &[f32],
            weight: &[f32],
            eps: f32,
        ) -> Result<Vec<f32>, MetalError> {
            validate_norm_vector("rms_norm_f32", input, weight, eps)?;
            self.rms_norm_validated(input, weight, eps)
        }

        /// Fused LayerNorm on the GPU:
        /// `(x - mean) * weight / sqrt(var + eps) + bias` with biased variance.
        pub fn layer_norm_f32(
            &self,
            input: &[f32],
            weight: &[f32],
            bias: &[f32],
            eps: f32,
        ) -> Result<Vec<f32>, MetalError> {
            validate_layer_norm(input, weight, bias, eps)?;
            self.layer_norm_validated(input, weight, bias, eps)
        }

        /// Element-wise SiLU on the GPU: `x / (1 + exp(-x))`.
        pub fn silu_f32(&self, input: &[f32]) -> Result<Vec<f32>, MetalError> {
            validate_silu(input)?;
            self.silu_validated(input)
        }

        /// In-place-style RoPE on the GPU over `[seq_len, num_heads, head_dim]`.
        ///
        /// `input` is validated as a positive multiple of `num_heads * head_dim`;
        /// token `t` uses position `start_position + t`. `rotary_dim` must be
        /// even and <= `head_dim`; when `adjacent` is true pairs are
        /// `(2i, 2i+1)`, otherwise half-split `(i, i + rotary_dim/2)`. The
        /// returned Vec contains the rotated data (the upload buffer is updated
        /// in place by the kernel).
        #[allow(clippy::too_many_arguments)]
        pub fn rope_f32(
            &self,
            input: &[f32],
            num_heads: usize,
            head_dim: usize,
            rotary_dim: usize,
            base: f32,
            start_position: usize,
            adjacent: bool,
        ) -> Result<Vec<f32>, MetalError> {
            validate_rope(input, num_heads, head_dim, rotary_dim, base, start_position)?;
            self.rope_validated(
                input,
                num_heads,
                head_dim,
                rotary_dim,
                base,
                start_position,
                adjacent,
            )
        }

        /// Multi-head / grouped-query scaled dot-product attention on the GPU.
        ///
        /// `query` is `[queries, num_heads, head_dim]`, `key` and `value` are
        /// `[keys, num_kv_heads, head_dim]` (token-major, the same layout as
        /// `forward::KvCache` storage), and the output is
        /// `[queries, num_heads, head_dim]`. Query head `h` reads KV head
        /// `h / (num_heads / num_kv_heads)`; `num_heads` must be divisible by
        /// `num_kv_heads`. With `causal = true` (requires `queries <= keys`),
        /// query token `q` attends keys `0..=(keys - queries + q)`, which makes
        /// a cached decode (`queries == 1`) attend the whole cache and a prefill
        /// chunk attend its cached prefix plus itself. Inputs and `scale` must
        /// be finite; two kernels run in one command buffer with a temporary
        /// scores buffer of `queries * num_heads * keys` F32 elements.
        #[allow(clippy::too_many_arguments)]
        pub fn attention_gqa_f32(
            &self,
            query: &[f32],
            key: &[f32],
            value: &[f32],
            queries: usize,
            keys: usize,
            num_heads: usize,
            num_kv_heads: usize,
            head_dim: usize,
            causal: bool,
            scale: f32,
        ) -> Result<Vec<f32>, MetalError> {
            validate_gqa_attention(
                query,
                key,
                value,
                queries,
                keys,
                num_heads,
                num_kv_heads,
                head_dim,
                causal,
                scale,
            )?;
            self.attention_gqa_validated(
                query,
                key,
                value,
                queries,
                keys,
                num_heads,
                num_kv_heads,
                head_dim,
                causal,
                scale,
            )
        }

        fn upload(
            &self,
            operation: &'static str,
            label: &str,
            values: &[f32],
        ) -> Result<Buffer, MetalError> {
            let bytes = values.len().checked_mul(size_of::<f32>()).ok_or_else(|| {
                MetalError::shape(
                    operation,
                    format!("input `{label}` byte size overflows usize"),
                )
            })?;
            let bytes_u64 = bytes as u64;
            let limit = self.device.max_buffer_length();
            if bytes_u64 > limit {
                return Err(MetalError::BufferTooLarge {
                    operation,
                    bytes,
                    limit,
                });
            }
            // SAFETY: `values` is a valid slice of exactly `bytes` bytes and
            // `newBufferWithBytes` copies it synchronously into shared storage.
            Ok(self.device.new_buffer_with_data(
                values.as_ptr().cast(),
                bytes_u64,
                MTLResourceOptions::StorageModeShared,
            ))
        }

        fn upload_raw(&self, operation: &'static str, bytes: &[u8]) -> Result<Buffer, MetalError> {
            let bytes_u64 = bytes.len() as u64;
            let limit = self.device.max_buffer_length();
            if bytes_u64 > limit {
                return Err(MetalError::BufferTooLarge {
                    operation,
                    bytes: bytes.len(),
                    limit,
                });
            }
            // SAFETY: `bytes` is a valid slice of exactly `bytes.len()` bytes
            // and `newBufferWithBytes` copies it synchronously into shared storage.
            Ok(self.device.new_buffer_with_data(
                bytes.as_ptr().cast(),
                bytes_u64,
                MTLResourceOptions::StorageModeShared,
            ))
        }

        fn upload_u16(
            &self,
            operation: &'static str,
            values: &[u16],
        ) -> Result<Buffer, MetalError> {
            let byte_len = values.len().checked_mul(size_of::<u16>()).ok_or_else(|| {
                MetalError::shape(operation, "16-bit input byte size overflows usize")
            })?;
            // SAFETY: `values` is a valid slice of `values.len()` u16 values
            // and `byte_len == values.len() * 2`; the bytes are copied into the
            // Metal buffer by `upload_raw`.
            let bytes =
                unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) };
            self.upload_raw(operation, bytes)
        }

        fn output_buffer(
            &self,
            operation: &'static str,
            elements: usize,
        ) -> Result<Buffer, MetalError> {
            let bytes = elements.checked_mul(size_of::<f32>()).ok_or_else(|| {
                MetalError::shape(
                    operation,
                    format!("output byte size for {elements} elements overflows usize"),
                )
            })?;
            let bytes_u64 = bytes as u64;
            let limit = self.device.max_buffer_length();
            if bytes_u64 > limit {
                return Err(MetalError::BufferTooLarge {
                    operation,
                    bytes,
                    limit,
                });
            }
            Ok(self
                .device
                .new_buffer(bytes_u64, MTLResourceOptions::StorageModeShared))
        }

        fn group_size(pipeline: &ComputePipelineState, work_items: u64) -> u64 {
            let max = pipeline.max_total_threads_per_threadgroup().clamp(1, 256);
            work_items.min(max).max(1)
        }

        fn finish(
            &self,
            operation: &'static str,
            command_buffer: &CommandBufferRef,
        ) -> Result<(), MetalError> {
            command_buffer.commit();
            command_buffer.wait_until_completed();
            let status = command_buffer.status();
            if status != MTLCommandBufferStatus::Completed {
                return Err(MetalError::Command {
                    operation,
                    detail: format!("command buffer finished with status {status:?}"),
                });
            }
            Ok(())
        }

        fn read_f32(buffer: &Buffer, elements: usize) -> Vec<f32> {
            // SAFETY: `buffer` uses shared storage and holds exactly
            // `elements` f32 values; the command buffer that wrote it has been
            // committed and waited on before this function is called.
            let values =
                unsafe { std::slice::from_raw_parts(buffer.contents() as *const f32, elements) };
            values.to_vec()
        }

        fn vector_add_validated(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "vector_add";
            let n = a.len();
            let n_u32 = u32::try_from(n)
                .map_err(|_| MetalError::shape(OP, format!("length {n} exceeds u32 indexing")))?;
            let a_buffer = self.upload(OP, "a", a)?;
            let b_buffer = self.upload(OP, "b", b)?;
            let out_buffer = self.output_buffer(OP, n)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.vector_add_pipeline);
            encoder.set_buffer(0, Some(a_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(b_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(3, size_of::<u32>() as u64, (&n_u32 as *const u32).cast());
            let work_items = n as u64;
            let group = Self::group_size(&self.vector_add_pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, n))
        }

        fn gemv_validated(
            &self,
            matrix: &[f32],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "gemv_f32";
            let rows_u32 = u32::try_from(rows)
                .map_err(|_| MetalError::shape(OP, format!("rows {rows} exceeds u32 indexing")))?;
            let cols_u32 = u32::try_from(cols)
                .map_err(|_| MetalError::shape(OP, format!("cols {cols} exceeds u32 indexing")))?;
            let matrix_buffer = self.upload(OP, "matrix", matrix)?;
            let vector_buffer = self.upload(OP, "vector", vector)?;
            let out_buffer = self.output_buffer(OP, rows)?;
            // `float4` loads require every row and the vector to start on a
            // 16-byte boundary in the Metal buffer, i.e. `cols % 4 == 0`.
            let vectorized = cols.is_multiple_of(4);
            let pipeline = if vectorized {
                &self.gemv_vec4_pipeline
            } else {
                &self.gemv_pipeline
            };

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(matrix_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(vector_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(3, size_of::<u32>() as u64, (&rows_u32 as *const u32).cast());
            if vectorized {
                let cols4_u32 = cols_u32 / 4;
                encoder.set_bytes(
                    4,
                    size_of::<u32>() as u64,
                    (&cols4_u32 as *const u32).cast(),
                );
            } else {
                encoder.set_bytes(4, size_of::<u32>() as u64, (&cols_u32 as *const u32).cast());
            }
            let work_items = rows as u64;
            let group = Self::group_size(pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, rows))
        }

        fn matmul_validated(
            &self,
            lhs: &[f32],
            rows: usize,
            inner: usize,
            rhs: &[f32],
            cols: usize,
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "matmul_f32";
            let rows_u32 = u32::try_from(rows)
                .map_err(|_| MetalError::shape(OP, format!("rows {rows} exceeds u32 indexing")))?;
            let inner_u32 = u32::try_from(inner).map_err(|_| {
                MetalError::shape(OP, format!("inner dimension {inner} exceeds u32 indexing"))
            })?;
            let cols_u32 = u32::try_from(cols)
                .map_err(|_| MetalError::shape(OP, format!("cols {cols} exceeds u32 indexing")))?;
            let total = checked_product(OP, "output rows * cols", rows, cols)?;
            let lhs_buffer = self.upload(OP, "lhs", lhs)?;
            let rhs_buffer = self.upload(OP, "rhs", rhs)?;
            let out_buffer = self.output_buffer(OP, total)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_buffer(0, Some(lhs_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(rhs_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(3, size_of::<u32>() as u64, (&rows_u32 as *const u32).cast());
            encoder.set_bytes(
                4,
                size_of::<u32>() as u64,
                (&inner_u32 as *const u32).cast(),
            );
            encoder.set_bytes(5, size_of::<u32>() as u64, (&cols_u32 as *const u32).cast());
            // The tiled kernel uses a 16x16 threadgroup (256 threads) and two
            // 16x16 threadgroup-memory tiles. Fall back to the scalar kernel on
            // a device whose pipeline cannot host 256 threads per threadgroup.
            if self
                .matmul_tiled_pipeline
                .max_total_threads_per_threadgroup()
                >= 256
            {
                encoder.set_compute_pipeline_state(&self.matmul_tiled_pipeline);
                encoder.dispatch_thread_groups(
                    MTLSize::new(ceil_div(cols as u64, 16), ceil_div(rows as u64, 16), 1),
                    MTLSize::new(16, 16, 1),
                );
            } else {
                encoder.set_compute_pipeline_state(&self.matmul_pipeline);
                let work_items = total as u64;
                let group = Self::group_size(&self.matmul_pipeline, work_items);
                encoder.dispatch_thread_groups(
                    MTLSize::new(ceil_div(work_items, group), 1, 1),
                    MTLSize::new(group, 1, 1),
                );
            }
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, total))
        }

        fn softmax_validated(&self, input: &[f32]) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "softmax_f32";
            let n = input.len();
            let n_u32 = u32::try_from(n).map_err(|_| {
                MetalError::shape(OP, format!("input length {n} exceeds u32 indexing"))
            })?;
            let input_buffer = self.upload(OP, "input", input)?;
            let out_buffer = self.output_buffer(OP, n)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.softmax_pipeline);
            encoder.set_buffer(0, Some(input_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(2, size_of::<u32>() as u64, (&n_u32 as *const u32).cast());
            // One thread performs the max pass, sum pass, and normalize pass.
            encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, n))
        }

        fn block_dequantize_validated(
            &self,
            values: &[f32],
            scales: &[f32],
            block_size: usize,
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "block_dequantize_f32";
            let n = values.len();
            let n_u32 = u32::try_from(n)
                .map_err(|_| MetalError::shape(OP, format!("length {n} exceeds u32 indexing")))?;
            let block_u32 = u32::try_from(block_size).map_err(|_| {
                MetalError::shape(OP, format!("block_size {block_size} exceeds u32 indexing"))
            })?;
            let values_buffer = self.upload(OP, "values", values)?;
            let scales_buffer = self.upload(OP, "scales", scales)?;
            let out_buffer = self.output_buffer(OP, n)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.block_dequantize_pipeline);
            encoder.set_buffer(0, Some(values_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(scales_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(3, size_of::<u32>() as u64, (&n_u32 as *const u32).cast());
            encoder.set_bytes(
                4,
                size_of::<u32>() as u64,
                (&block_u32 as *const u32).cast(),
            );
            let work_items = n as u64;
            let group = Self::group_size(&self.block_dequantize_pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, n))
        }

        fn block_scaled_gemv_validated(
            &self,
            matrix: &[f32],
            scales: &[f32],
            rows: usize,
            cols: usize,
            block_size: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "block_scaled_gemv_f32";
            let rows_u32 = u32::try_from(rows)
                .map_err(|_| MetalError::shape(OP, format!("rows {rows} exceeds u32 indexing")))?;
            let cols_u32 = u32::try_from(cols)
                .map_err(|_| MetalError::shape(OP, format!("cols {cols} exceeds u32 indexing")))?;
            let block_u32 = u32::try_from(block_size).map_err(|_| {
                MetalError::shape(OP, format!("block_size {block_size} exceeds u32 indexing"))
            })?;
            let blocks_u32 = cols_u32 / block_u32;
            let matrix_buffer = self.upload(OP, "matrix", matrix)?;
            let scales_buffer = self.upload(OP, "scales", scales)?;
            let vector_buffer = self.upload(OP, "vector", vector)?;
            let out_buffer = self.output_buffer(OP, rows)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.block_scaled_gemv_pipeline);
            encoder.set_buffer(0, Some(matrix_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(scales_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(vector_buffer.as_ref()), 0);
            encoder.set_buffer(3, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(4, size_of::<u32>() as u64, (&rows_u32 as *const u32).cast());
            encoder.set_bytes(5, size_of::<u32>() as u64, (&cols_u32 as *const u32).cast());
            encoder.set_bytes(
                6,
                size_of::<u32>() as u64,
                (&block_u32 as *const u32).cast(),
            );
            encoder.set_bytes(
                7,
                size_of::<u32>() as u64,
                (&blocks_u32 as *const u32).cast(),
            );
            let work_items = rows as u64;
            let group = Self::group_size(&self.block_scaled_gemv_pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, rows))
        }

        fn silu_mul_validated(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "silu_mul_f32";
            let n = gate.len();
            let n_u32 = u32::try_from(n)
                .map_err(|_| MetalError::shape(OP, format!("length {n} exceeds u32 indexing")))?;
            let gate_buffer = self.upload(OP, "gate", gate)?;
            let up_buffer = self.upload(OP, "up", up)?;
            let out_buffer = self.output_buffer(OP, n)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.silu_mul_pipeline);
            encoder.set_buffer(0, Some(gate_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(up_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(3, size_of::<u32>() as u64, (&n_u32 as *const u32).cast());
            let work_items = n as u64;
            let group = Self::group_size(&self.silu_mul_pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, n))
        }

        #[allow(clippy::too_many_arguments)]
        fn attention_validated(
            &self,
            query: &[f32],
            key: &[f32],
            value: &[f32],
            queries: usize,
            keys: usize,
            head_dim: usize,
            causal: bool,
            scale: f32,
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "attention_f32";
            let queries_u32 = u32::try_from(queries).map_err(|_| {
                MetalError::shape(OP, format!("queries {queries} exceeds u32 indexing"))
            })?;
            let keys_u32 = u32::try_from(keys)
                .map_err(|_| MetalError::shape(OP, format!("keys {keys} exceeds u32 indexing")))?;
            let head_dim_u32 = u32::try_from(head_dim).map_err(|_| {
                MetalError::shape(OP, format!("head_dim {head_dim} exceeds u32 indexing"))
            })?;
            let causal_u32 = u32::from(causal);
            let out_len = checked_product(OP, "output queries * head_dim", queries, head_dim)?;
            let scores_len = checked_product(OP, "scores queries * keys", queries, keys)?;
            let query_buffer = self.upload(OP, "query", query)?;
            let key_buffer = self.upload(OP, "key", key)?;
            let value_buffer = self.upload(OP, "value", value)?;
            let scores_buffer = self.output_buffer(OP, scores_len)?;
            let out_buffer = self.output_buffer(OP, out_len)?;

            let command_buffer = self.queue.new_command_buffer();
            {
                let encoder = command_buffer.new_compute_command_encoder();
                encoder.set_compute_pipeline_state(&self.attention_scores_pipeline);
                encoder.set_buffer(0, Some(query_buffer.as_ref()), 0);
                encoder.set_buffer(1, Some(key_buffer.as_ref()), 0);
                encoder.set_buffer(2, Some(scores_buffer.as_ref()), 0);
                encoder.set_bytes(
                    3,
                    size_of::<u32>() as u64,
                    (&queries_u32 as *const u32).cast(),
                );
                encoder.set_bytes(4, size_of::<u32>() as u64, (&keys_u32 as *const u32).cast());
                encoder.set_bytes(
                    5,
                    size_of::<u32>() as u64,
                    (&head_dim_u32 as *const u32).cast(),
                );
                encoder.set_bytes(6, size_of::<f32>() as u64, (&scale as *const f32).cast());
                encoder.set_bytes(
                    7,
                    size_of::<u32>() as u64,
                    (&causal_u32 as *const u32).cast(),
                );
                let work_items = queries as u64;
                let group = Self::group_size(&self.attention_scores_pipeline, work_items);
                encoder.dispatch_thread_groups(
                    MTLSize::new(ceil_div(work_items, group), 1, 1),
                    MTLSize::new(group, 1, 1),
                );
                encoder.end_encoding();
            }
            {
                let encoder = command_buffer.new_compute_command_encoder();
                encoder.set_compute_pipeline_state(&self.attention_weighted_pipeline);
                encoder.set_buffer(0, Some(scores_buffer.as_ref()), 0);
                encoder.set_buffer(1, Some(value_buffer.as_ref()), 0);
                encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
                encoder.set_bytes(
                    3,
                    size_of::<u32>() as u64,
                    (&queries_u32 as *const u32).cast(),
                );
                encoder.set_bytes(4, size_of::<u32>() as u64, (&keys_u32 as *const u32).cast());
                encoder.set_bytes(
                    5,
                    size_of::<u32>() as u64,
                    (&head_dim_u32 as *const u32).cast(),
                );
                let work_items = out_len as u64;
                let group = Self::group_size(&self.attention_weighted_pipeline, work_items);
                encoder.dispatch_thread_groups(
                    MTLSize::new(ceil_div(work_items, group), 1, 1),
                    MTLSize::new(group, 1, 1),
                );
                encoder.end_encoding();
            }
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, out_len))
        }

        fn gemv_f16_block_scaled_validated(
            &self,
            matrix: &[u16],
            scales: &[f32],
            rows: usize,
            cols: usize,
            block_size: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            self.gemv_block_16_validated(
                "gemv_f16_block_scaled_f32",
                &self.f16_block_gemv_pipeline,
                matrix,
                scales,
                rows,
                cols,
                block_size,
                vector,
            )
        }

        fn gemv_bf16_block_scaled_validated(
            &self,
            matrix: &[u16],
            scales: &[f32],
            rows: usize,
            cols: usize,
            block_size: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            self.gemv_block_16_validated(
                "gemv_bf16_block_scaled_f32",
                &self.bf16_block_gemv_pipeline,
                matrix,
                scales,
                rows,
                cols,
                block_size,
                vector,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn gemv_block_16_validated(
            &self,
            operation: &'static str,
            pipeline: &ComputePipelineState,
            matrix: &[u16],
            scales: &[f32],
            rows: usize,
            cols: usize,
            block_size: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            let rows_u32 = u32::try_from(rows).map_err(|_| {
                MetalError::shape(operation, format!("rows {rows} exceeds u32 indexing"))
            })?;
            let cols_u32 = u32::try_from(cols).map_err(|_| {
                MetalError::shape(operation, format!("cols {cols} exceeds u32 indexing"))
            })?;
            let block_u32 = u32::try_from(block_size).map_err(|_| {
                MetalError::shape(
                    operation,
                    format!("block_size {block_size} exceeds u32 indexing"),
                )
            })?;
            let blocks_u32 = cols_u32 / block_u32;
            let matrix_buffer = self.upload_u16(operation, matrix)?;
            let scales_buffer = self.upload(operation, "scales", scales)?;
            let vector_buffer = self.upload(operation, "vector", vector)?;
            let out_buffer = self.output_buffer(operation, rows)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(matrix_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(scales_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(vector_buffer.as_ref()), 0);
            encoder.set_buffer(3, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(4, size_of::<u32>() as u64, (&rows_u32 as *const u32).cast());
            encoder.set_bytes(5, size_of::<u32>() as u64, (&cols_u32 as *const u32).cast());
            encoder.set_bytes(
                6,
                size_of::<u32>() as u64,
                (&block_u32 as *const u32).cast(),
            );
            encoder.set_bytes(
                7,
                size_of::<u32>() as u64,
                (&blocks_u32 as *const u32).cast(),
            );
            let work_items = rows as u64;
            let group = Self::group_size(pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(operation, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, rows))
        }

        fn q8_0_gemv_validated(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "q8_0_gemv_f32";
            let rows_u32 = u32::try_from(rows)
                .map_err(|_| MetalError::shape(OP, format!("rows {rows} exceeds u32 indexing")))?;
            let cols_u32 = u32::try_from(cols)
                .map_err(|_| MetalError::shape(OP, format!("cols {cols} exceeds u32 indexing")))?;
            let blocks_u32 = cols_u32 / 32;
            let blocks_buffer = self.upload_raw(OP, blocks)?;
            let vector_buffer = self.upload(OP, "vector", vector)?;
            let out_buffer = self.output_buffer(OP, rows)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.q8_0_gemv_pipeline);
            encoder.set_buffer(0, Some(blocks_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(vector_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(3, size_of::<u32>() as u64, (&rows_u32 as *const u32).cast());
            encoder.set_bytes(
                4,
                size_of::<u32>() as u64,
                (&blocks_u32 as *const u32).cast(),
            );
            let work_items = rows as u64;
            let group = Self::group_size(&self.q8_0_gemv_pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, rows))
        }

        fn q4_0_gemv_validated(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            self.ggml_gemv_validated(
                "q4_0_gemv_f32",
                &self.q4_0_gemv_pipeline,
                blocks,
                rows,
                cols,
                vector,
                32,
            )
        }

        fn q4_1_gemv_validated(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            self.ggml_gemv_validated(
                "q4_1_gemv_f32",
                &self.q4_1_gemv_pipeline,
                blocks,
                rows,
                cols,
                vector,
                32,
            )
        }

        fn q4_k_gemv_validated(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            self.ggml_gemv_validated(
                "q4_k_gemv_f32",
                &self.q4_k_gemv_pipeline,
                blocks,
                rows,
                cols,
                vector,
                256,
            )
        }

        fn q6_k_gemv_validated(
            &self,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            self.ggml_gemv_validated(
                "q6_k_gemv_f32",
                &self.q6_k_gemv_pipeline,
                blocks,
                rows,
                cols,
                vector,
                256,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn ggml_gemv_validated(
            &self,
            operation: &'static str,
            pipeline: &ComputePipelineState,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            vector: &[f32],
            block_elements: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let rows_u32 = u32::try_from(rows).map_err(|_| {
                MetalError::shape(operation, format!("rows {rows} exceeds u32 indexing"))
            })?;
            let blocks_per_row = cols / block_elements;
            let blocks_u32 = u32::try_from(blocks_per_row).map_err(|_| {
                MetalError::shape(
                    operation,
                    format!("blocks_per_row {blocks_per_row} exceeds u32 indexing"),
                )
            })?;
            let blocks_buffer = self.upload_raw(operation, blocks)?;
            let vector_buffer = self.upload(operation, "vector", vector)?;
            let out_buffer = self.output_buffer(operation, rows)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(blocks_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(vector_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(3, size_of::<u32>() as u64, (&rows_u32 as *const u32).cast());
            encoder.set_bytes(
                4,
                size_of::<u32>() as u64,
                (&blocks_u32 as *const u32).cast(),
            );
            let work_items = rows as u64;
            let group = Self::group_size(pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(operation, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, rows))
        }

        #[allow(clippy::too_many_arguments)]
        fn ggml_gemm_validated(
            &self,
            operation: &'static str,
            pipeline: &ComputePipelineState,
            blocks: &[u8],
            rows: usize,
            cols: usize,
            inputs: &[f32],
            tokens: usize,
            block_elements: usize,
            output_len: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let rows_u32 = u32::try_from(rows).map_err(|_| {
                MetalError::shape(operation, format!("rows {rows} exceeds u32 indexing"))
            })?;
            let blocks_per_row = cols / block_elements;
            let blocks_u32 = u32::try_from(blocks_per_row).map_err(|_| {
                MetalError::shape(
                    operation,
                    format!("blocks_per_row {blocks_per_row} exceeds u32 indexing"),
                )
            })?;
            let tokens_u32 = u32::try_from(tokens).map_err(|_| {
                MetalError::shape(operation, format!("tokens {tokens} exceeds u32 indexing"))
            })?;
            let blocks_buffer = self.upload_raw(operation, blocks)?;
            let inputs_buffer = self.upload(operation, "inputs", inputs)?;
            let out_buffer = self.output_buffer(operation, output_len)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(blocks_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(inputs_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(3, size_of::<u32>() as u64, (&rows_u32 as *const u32).cast());
            encoder.set_bytes(
                4,
                size_of::<u32>() as u64,
                (&blocks_u32 as *const u32).cast(),
            );
            encoder.set_bytes(
                5,
                size_of::<u32>() as u64,
                (&tokens_u32 as *const u32).cast(),
            );
            let work_items = output_len as u64;
            let group = Self::group_size(pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(operation, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, output_len))
        }

        fn norm_group_size(pipeline: &ComputePipelineState) -> u64 {
            let max = pipeline.max_total_threads_per_threadgroup().clamp(1, 256);
            if max.is_power_of_two() {
                max
            } else {
                1u64 << (63 - max.leading_zeros())
            }
        }

        fn rms_norm_validated(
            &self,
            input: &[f32],
            weight: &[f32],
            eps: f32,
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "rms_norm_f32";
            let n = input.len();
            let n_u32 = u32::try_from(n)
                .map_err(|_| MetalError::shape(OP, format!("length {n} exceeds u32 indexing")))?;
            let group = Self::norm_group_size(&self.rms_norm_pipeline);
            let group_u32 = group as u32;
            let input_buffer = self.upload(OP, "input", input)?;
            let weight_buffer = self.upload(OP, "weight", weight)?;
            let out_buffer = self.output_buffer(OP, n)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.rms_norm_pipeline);
            encoder.set_buffer(0, Some(input_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(weight_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(3, size_of::<u32>() as u64, (&n_u32 as *const u32).cast());
            encoder.set_bytes(4, size_of::<f32>() as u64, (&eps as *const f32).cast());
            encoder.set_bytes(
                5,
                size_of::<u32>() as u64,
                (&group_u32 as *const u32).cast(),
            );
            encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(group, 1, 1));
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, n))
        }

        fn layer_norm_validated(
            &self,
            input: &[f32],
            weight: &[f32],
            bias: &[f32],
            eps: f32,
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "layer_norm_f32";
            let n = input.len();
            let n_u32 = u32::try_from(n)
                .map_err(|_| MetalError::shape(OP, format!("length {n} exceeds u32 indexing")))?;
            let group = Self::norm_group_size(&self.layer_norm_pipeline);
            let group_u32 = group as u32;
            let input_buffer = self.upload(OP, "input", input)?;
            let weight_buffer = self.upload(OP, "weight", weight)?;
            let bias_buffer = self.upload(OP, "bias", bias)?;
            let out_buffer = self.output_buffer(OP, n)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.layer_norm_pipeline);
            encoder.set_buffer(0, Some(input_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(weight_buffer.as_ref()), 0);
            encoder.set_buffer(2, Some(bias_buffer.as_ref()), 0);
            encoder.set_buffer(3, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(4, size_of::<u32>() as u64, (&n_u32 as *const u32).cast());
            encoder.set_bytes(5, size_of::<f32>() as u64, (&eps as *const f32).cast());
            encoder.set_bytes(
                6,
                size_of::<u32>() as u64,
                (&group_u32 as *const u32).cast(),
            );
            encoder.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(group, 1, 1));
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, n))
        }

        fn silu_validated(&self, input: &[f32]) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "silu_f32";
            let n = input.len();
            let n_u32 = u32::try_from(n)
                .map_err(|_| MetalError::shape(OP, format!("length {n} exceeds u32 indexing")))?;
            let input_buffer = self.upload(OP, "input", input)?;
            let out_buffer = self.output_buffer(OP, n)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.silu_pipeline);
            encoder.set_buffer(0, Some(input_buffer.as_ref()), 0);
            encoder.set_buffer(1, Some(out_buffer.as_ref()), 0);
            encoder.set_bytes(2, size_of::<u32>() as u64, (&n_u32 as *const u32).cast());
            let work_items = n as u64;
            let group = Self::group_size(&self.silu_pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, n))
        }

        #[allow(clippy::too_many_arguments)]
        fn rope_validated(
            &self,
            input: &[f32],
            num_heads: usize,
            head_dim: usize,
            rotary_dim: usize,
            base: f32,
            start_position: usize,
            adjacent: bool,
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "rope_f32";
            let total_pairs =
                validate_rope(input, num_heads, head_dim, rotary_dim, base, start_position)?;
            let num_heads_u32 = u32::try_from(num_heads).map_err(|_| {
                MetalError::shape(OP, format!("num_heads {num_heads} exceeds u32 indexing"))
            })?;
            let head_dim_u32 = u32::try_from(head_dim).map_err(|_| {
                MetalError::shape(OP, format!("head_dim {head_dim} exceeds u32 indexing"))
            })?;
            let rotary_dim_u32 = u32::try_from(rotary_dim).map_err(|_| {
                MetalError::shape(OP, format!("rotary_dim {rotary_dim} exceeds u32 indexing"))
            })?;
            let start_u32 = u32::try_from(start_position).map_err(|_| {
                MetalError::shape(
                    OP,
                    format!("start_position {start_position} exceeds u32 indexing"),
                )
            })?;
            let adjacent_u32 = u32::from(adjacent);
            let total_pairs_u32 = u32::try_from(total_pairs).map_err(|_| {
                MetalError::shape(
                    OP,
                    format!("total_pairs {total_pairs} exceeds u32 indexing"),
                )
            })?;
            let data_buffer = self.upload(OP, "data", input)?;

            let command_buffer = self.queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            encoder.set_compute_pipeline_state(&self.rope_pipeline);
            encoder.set_buffer(0, Some(data_buffer.as_ref()), 0);
            encoder.set_bytes(
                1,
                size_of::<u32>() as u64,
                (&num_heads_u32 as *const u32).cast(),
            );
            encoder.set_bytes(
                2,
                size_of::<u32>() as u64,
                (&head_dim_u32 as *const u32).cast(),
            );
            encoder.set_bytes(
                3,
                size_of::<u32>() as u64,
                (&rotary_dim_u32 as *const u32).cast(),
            );
            encoder.set_bytes(4, size_of::<f32>() as u64, (&base as *const f32).cast());
            encoder.set_bytes(
                5,
                size_of::<u32>() as u64,
                (&start_u32 as *const u32).cast(),
            );
            encoder.set_bytes(
                6,
                size_of::<u32>() as u64,
                (&adjacent_u32 as *const u32).cast(),
            );
            encoder.set_bytes(
                7,
                size_of::<u32>() as u64,
                (&total_pairs_u32 as *const u32).cast(),
            );
            let work_items = total_pairs as u64;
            let group = Self::group_size(&self.rope_pipeline, work_items);
            encoder.dispatch_thread_groups(
                MTLSize::new(ceil_div(work_items, group), 1, 1),
                MTLSize::new(group, 1, 1),
            );
            encoder.end_encoding();
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&data_buffer, input.len()))
        }

        #[allow(clippy::too_many_arguments)]
        fn attention_gqa_validated(
            &self,
            query: &[f32],
            key: &[f32],
            value: &[f32],
            queries: usize,
            keys: usize,
            num_heads: usize,
            num_kv_heads: usize,
            head_dim: usize,
            causal: bool,
            scale: f32,
        ) -> Result<Vec<f32>, MetalError> {
            const OP: &str = "attention_gqa_f32";
            let queries_u32 = u32::try_from(queries).map_err(|_| {
                MetalError::shape(OP, format!("queries {queries} exceeds u32 indexing"))
            })?;
            let keys_u32 = u32::try_from(keys)
                .map_err(|_| MetalError::shape(OP, format!("keys {keys} exceeds u32 indexing")))?;
            let heads_u32 = u32::try_from(num_heads).map_err(|_| {
                MetalError::shape(OP, format!("num_heads {num_heads} exceeds u32 indexing"))
            })?;
            let kv_heads_u32 = u32::try_from(num_kv_heads).map_err(|_| {
                MetalError::shape(
                    OP,
                    format!("num_kv_heads {num_kv_heads} exceeds u32 indexing"),
                )
            })?;
            let group_size = num_heads / num_kv_heads;
            let group_u32 = u32::try_from(group_size).map_err(|_| {
                MetalError::shape(OP, format!("group_size {group_size} exceeds u32 indexing"))
            })?;
            let head_dim_u32 = u32::try_from(head_dim).map_err(|_| {
                MetalError::shape(OP, format!("head_dim {head_dim} exceeds u32 indexing"))
            })?;
            let causal_u32 = u32::from(causal);
            let out_len = checked_product(OP, "query queries * num_heads", queries, num_heads)
                .and_then(|rows| checked_product(OP, "query elements", rows, head_dim))?;
            let scores_len = checked_product(OP, "scores queries * num_heads", queries, num_heads)
                .and_then(|rows| checked_product(OP, "scores elements", rows, keys))?;
            let query_buffer = self.upload(OP, "query", query)?;
            let key_buffer = self.upload(OP, "key", key)?;
            let value_buffer = self.upload(OP, "value", value)?;
            let scores_buffer = self.output_buffer(OP, scores_len)?;
            let out_buffer = self.output_buffer(OP, out_len)?;

            let command_buffer = self.queue.new_command_buffer();
            {
                let encoder = command_buffer.new_compute_command_encoder();
                encoder.set_compute_pipeline_state(&self.gqa_scores_pipeline);
                encoder.set_buffer(0, Some(query_buffer.as_ref()), 0);
                encoder.set_buffer(1, Some(key_buffer.as_ref()), 0);
                encoder.set_buffer(2, Some(scores_buffer.as_ref()), 0);
                encoder.set_bytes(
                    3,
                    size_of::<u32>() as u64,
                    (&queries_u32 as *const u32).cast(),
                );
                encoder.set_bytes(4, size_of::<u32>() as u64, (&keys_u32 as *const u32).cast());
                encoder.set_bytes(
                    5,
                    size_of::<u32>() as u64,
                    (&heads_u32 as *const u32).cast(),
                );
                encoder.set_bytes(
                    6,
                    size_of::<u32>() as u64,
                    (&kv_heads_u32 as *const u32).cast(),
                );
                encoder.set_bytes(
                    7,
                    size_of::<u32>() as u64,
                    (&group_u32 as *const u32).cast(),
                );
                encoder.set_bytes(
                    8,
                    size_of::<u32>() as u64,
                    (&head_dim_u32 as *const u32).cast(),
                );
                encoder.set_bytes(9, size_of::<f32>() as u64, (&scale as *const f32).cast());
                encoder.set_bytes(
                    10,
                    size_of::<u32>() as u64,
                    (&causal_u32 as *const u32).cast(),
                );
                let work_items = queries_u32 as u64 * num_heads as u64;
                let group = Self::group_size(&self.gqa_scores_pipeline, work_items);
                encoder.dispatch_thread_groups(
                    MTLSize::new(ceil_div(work_items, group), 1, 1),
                    MTLSize::new(group, 1, 1),
                );
                encoder.end_encoding();
            }
            {
                let encoder = command_buffer.new_compute_command_encoder();
                encoder.set_compute_pipeline_state(&self.gqa_weighted_pipeline);
                encoder.set_buffer(0, Some(scores_buffer.as_ref()), 0);
                encoder.set_buffer(1, Some(value_buffer.as_ref()), 0);
                encoder.set_buffer(2, Some(out_buffer.as_ref()), 0);
                encoder.set_bytes(
                    3,
                    size_of::<u32>() as u64,
                    (&queries_u32 as *const u32).cast(),
                );
                encoder.set_bytes(4, size_of::<u32>() as u64, (&keys_u32 as *const u32).cast());
                encoder.set_bytes(
                    5,
                    size_of::<u32>() as u64,
                    (&heads_u32 as *const u32).cast(),
                );
                encoder.set_bytes(
                    6,
                    size_of::<u32>() as u64,
                    (&kv_heads_u32 as *const u32).cast(),
                );
                encoder.set_bytes(
                    7,
                    size_of::<u32>() as u64,
                    (&group_u32 as *const u32).cast(),
                );
                encoder.set_bytes(
                    8,
                    size_of::<u32>() as u64,
                    (&head_dim_u32 as *const u32).cast(),
                );
                let work_items = out_len as u64;
                let group = Self::group_size(&self.gqa_weighted_pipeline, work_items);
                encoder.dispatch_thread_groups(
                    MTLSize::new(ceil_div(work_items, group), 1, 1),
                    MTLSize::new(group, 1, 1),
                );
                encoder.end_encoding();
            }
            self.finish(OP, command_buffer)?;
            Ok(Self::read_f32(&out_buffer, out_len))
        }
    }
}

#[cfg(target_os = "macos")]
pub use platform::MetalDevice;

/// Non-macOS placeholder: the type exists so callers compile, but no instance
/// can be opened and every operation reports [`MetalError::Unavailable`].
#[cfg(not(target_os = "macos"))]
#[derive(Debug)]
pub struct MetalDevice {
    _private: (),
}

#[cfg(not(target_os = "macos"))]
impl MetalDevice {
    /// Always fails on non-macOS targets; [`MetalBackend::open`] turns this into
    /// a recorded CPU fallback.
    pub fn new() -> Result<Self, MetalError> {
        Err(MetalError::Unavailable {
            detail: format!(
                "Metal kernels are only compiled for macOS targets (this target is {})",
                std::env::consts::OS
            ),
        })
    }

    /// Placeholder metadata; unreachable because no non-macOS instance exists.
    pub fn info(&self) -> MetalDeviceInfo {
        MetalDeviceInfo {
            name: "unavailable".to_string(),
            max_buffer_length: 0,
            max_threads_per_threadgroup: 0,
        }
    }

    /// Always fails on non-macOS targets.
    pub fn vector_add(&self, _a: &[f32], _b: &[f32]) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("vector_add"))
    }

    /// Always fails on non-macOS targets.
    pub fn gemv_f32(
        &self,
        _matrix: &[f32],
        _rows: usize,
        _cols: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("gemv_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn matmul_f32(
        &self,
        _lhs: &[f32],
        _rows: usize,
        _inner: usize,
        _rhs: &[f32],
        _cols: usize,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("matmul_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn softmax_f32(&self, _input: &[f32]) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("softmax_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn block_dequantize_f32(
        &self,
        _values: &[f32],
        _scales: &[f32],
        _block_size: usize,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("block_dequantize_f32"))
    }

    /// Always fails on non-macOS targets.
    #[allow(clippy::too_many_arguments)]
    pub fn block_scaled_gemv_f32(
        &self,
        _matrix: &[f32],
        _scales: &[f32],
        _rows: usize,
        _cols: usize,
        _block_size: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("block_scaled_gemv_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn silu_mul_f32(&self, _gate: &[f32], _up: &[f32]) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("silu_mul_f32"))
    }

    /// Always fails on non-macOS targets.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_f32(
        &self,
        _query: &[f32],
        _key: &[f32],
        _value: &[f32],
        _queries: usize,
        _keys: usize,
        _head_dim: usize,
        _causal: bool,
        _scale: f32,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("attention_f32"))
    }

    /// Always fails on non-macOS targets.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f16_block_scaled_f32(
        &self,
        _matrix: &[u16],
        _scales: &[f32],
        _rows: usize,
        _cols: usize,
        _block_size: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("gemv_f16_block_scaled_f32"))
    }

    /// Always fails on non-macOS targets.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_bf16_block_scaled_f32(
        &self,
        _matrix: &[u16],
        _scales: &[f32],
        _rows: usize,
        _cols: usize,
        _block_size: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("gemv_bf16_block_scaled_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q8_0_gemv_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q8_0_gemv_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q4_0_gemv_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q4_0_gemv_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q4_1_gemv_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q4_1_gemv_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q4_k_gemv_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q4_k_gemv_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q6_k_gemv_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q6_k_gemv_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q4_0_gemm_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _inputs: &[f32],
        _tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q4_0_gemm_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q4_1_gemm_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _inputs: &[f32],
        _tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q4_1_gemm_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q4_k_gemm_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _inputs: &[f32],
        _tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q4_k_gemm_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q6_k_gemm_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _inputs: &[f32],
        _tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q6_k_gemm_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn q8_0_gemm_f32(
        &self,
        _blocks: &[u8],
        _rows: usize,
        _cols: usize,
        _inputs: &[f32],
        _tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("q8_0_gemm_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn rms_norm_f32(
        &self,
        _input: &[f32],
        _weight: &[f32],
        _eps: f32,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("rms_norm_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn layer_norm_f32(
        &self,
        _input: &[f32],
        _weight: &[f32],
        _bias: &[f32],
        _eps: f32,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("layer_norm_f32"))
    }

    /// Always fails on non-macOS targets.
    pub fn silu_f32(&self, _input: &[f32]) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("silu_f32"))
    }

    /// Always fails on non-macOS targets.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f32(
        &self,
        _input: &[f32],
        _num_heads: usize,
        _head_dim: usize,
        _rotary_dim: usize,
        _base: f32,
        _start_position: usize,
        _adjacent: bool,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("rope_f32"))
    }

    /// Always fails on non-macOS targets.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_gqa_f32(
        &self,
        _query: &[f32],
        _key: &[f32],
        _value: &[f32],
        _queries: usize,
        _keys: usize,
        _num_heads: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
        _causal: bool,
        _scale: f32,
    ) -> Result<Vec<f32>, MetalError> {
        Err(self.unavailable("attention_gqa_f32"))
    }

    fn unavailable(&self, operation: &'static str) -> MetalError {
        MetalError::Unavailable {
            detail: format!("Metal is not compiled for this target ({operation})"),
        }
    }
}

/// Metal backend with CPU fallback.
///
/// [`MetalBackend::open`] chooses Metal when the device opens and the MSL
/// compiles, otherwise CPU with the recorded error. Direct operations
/// (`vector_add`, `gemv_f32`, `matmul_f32`, `softmax_f32`) use the chosen unit
/// and propagate typed errors; the `*_with_fallback` variants additionally
/// retry on the CPU if a Metal dispatch fails and report which unit ran.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum MetalBackend {
    /// Operations run on the real Metal device.
    Metal(MetalDevice),
    /// CPU-only fallback; `reason` records why Metal was not opened or was
    /// explicitly disabled.
    Cpu { reason: String },
}

impl MetalBackend {
    /// Try to open the system-default Metal device and compile the kernels.
    /// Any failure records its `Display` message and selects the CPU fallback.
    pub fn open() -> Self {
        match MetalDevice::new() {
            Ok(device) => Self::Metal(device),
            Err(error) => Self::Cpu {
                reason: error.to_string(),
            },
        }
    }

    /// Build an explicitly CPU-only backend with a caller-provided reason.
    pub fn cpu(reason: impl Into<String>) -> Self {
        Self::Cpu {
            reason: reason.into(),
        }
    }

    /// The unit direct operations use.
    pub fn unit(&self) -> ComputeUnit {
        match self {
            Self::Metal(_) => ComputeUnit::Metal,
            Self::Cpu { reason } => ComputeUnit::CpuFallback {
                reason: reason.clone(),
            },
        }
    }

    /// The open Metal device, if this backend chose Metal.
    pub fn metal_device(&self) -> Option<&MetalDevice> {
        match self {
            Self::Metal(device) => Some(device),
            Self::Cpu { .. } => None,
        }
    }

    /// Why this backend is on the CPU, if it is.
    pub fn fallback_reason(&self) -> Option<&str> {
        match self {
            Self::Metal(_) => None,
            Self::Cpu { reason } => Some(reason),
        }
    }

    /// Element-wise F32 add on the selected unit.
    pub fn vector_add(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.vector_add(a, b),
            Self::Cpu { .. } => {
                validate_vector_add(a, b)?;
                Ok(cpu::vector_add(a, b))
            }
        }
    }

    /// F32 GEMV on the selected unit (`matrix` is row-major `rows x cols`).
    pub fn gemv_f32(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.gemv_f32(matrix, rows, cols, vector),
            Self::Cpu { .. } => {
                validate_gemv(matrix, rows, cols, vector)?;
                Ok(cpu::gemv_f32(matrix, rows, cols, vector))
            }
        }
    }

    /// F32 matmul on the selected unit (`lhs` `rows x inner`, `rhs` `inner x cols`).
    pub fn matmul_f32(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        rhs: &[f32],
        cols: usize,
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.matmul_f32(lhs, rows, inner, rhs, cols),
            Self::Cpu { .. } => {
                validate_matmul(lhs, rows, inner, rhs, cols)?;
                Ok(cpu::matmul_f32(lhs, rows, inner, rhs, cols))
            }
        }
    }

    /// F32 softmax on the selected unit.
    pub fn softmax_f32(&self, input: &[f32]) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.softmax_f32(input),
            Self::Cpu { .. } => {
                validate_softmax(input)?;
                Ok(cpu::softmax_f32(input))
            }
        }
    }

    /// Block F32 dequantize on the selected unit.
    pub fn block_dequantize_f32(
        &self,
        values: &[f32],
        scales: &[f32],
        block_size: usize,
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.block_dequantize_f32(values, scales, block_size),
            Self::Cpu { .. } => {
                validate_block_dequantize(values, scales, block_size)?;
                Ok(cpu::block_dequantize_f32(values, scales, block_size))
            }
        }
    }

    /// Fused block-scaled F32 GEMV on the selected unit.
    #[allow(clippy::too_many_arguments)]
    pub fn block_scaled_gemv_f32(
        &self,
        matrix: &[f32],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => {
                device.block_scaled_gemv_f32(matrix, scales, rows, cols, block_size, vector)
            }
            Self::Cpu { .. } => {
                validate_block_scaled_gemv(matrix, scales, rows, cols, block_size, vector)?;
                Ok(cpu::block_scaled_gemv_f32(
                    matrix, scales, rows, cols, block_size, vector,
                ))
            }
        }
    }

    /// Fused SiLU-multiply on the selected unit.
    pub fn silu_mul_f32(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.silu_mul_f32(gate, up),
            Self::Cpu { .. } => {
                validate_silu_mul(gate, up)?;
                Ok(cpu::silu_mul_f32(gate, up))
            }
        }
    }

    /// Fused RMSNorm on the selected unit.
    pub fn rms_norm_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, MetalError> {
        validate_norm_vector("rms_norm_f32", input, weight, eps)?;
        match self {
            Self::Metal(device) => device.rms_norm_f32(input, weight, eps),
            Self::Cpu { .. } => Ok(cpu::rms_norm_f32(input, weight, eps)),
        }
    }

    /// Fused LayerNorm on the selected unit.
    pub fn layer_norm_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, MetalError> {
        validate_layer_norm(input, weight, bias, eps)?;
        match self {
            Self::Metal(device) => device.layer_norm_f32(input, weight, bias, eps),
            Self::Cpu { .. } => Ok(cpu::layer_norm_f32(input, weight, bias, eps)),
        }
    }

    /// Element-wise SiLU on the selected unit.
    pub fn silu_f32(&self, input: &[f32]) -> Result<Vec<f32>, MetalError> {
        validate_silu(input)?;
        match self {
            Self::Metal(device) => device.silu_f32(input),
            Self::Cpu { .. } => Ok(cpu::silu_f32(input)),
        }
    }

    /// RoPE on `[seq_len, num_heads, head_dim]` on the selected unit.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f32(
        &self,
        input: &[f32],
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        base: f32,
        start_position: usize,
        adjacent: bool,
    ) -> Result<Vec<f32>, MetalError> {
        validate_rope(input, num_heads, head_dim, rotary_dim, base, start_position)?;
        match self {
            Self::Metal(device) => device.rope_f32(
                input,
                num_heads,
                head_dim,
                rotary_dim,
                base,
                start_position,
                adjacent,
            ),
            Self::Cpu { .. } => Ok(cpu::rope_f32(
                input,
                num_heads,
                head_dim,
                rotary_dim,
                base,
                start_position,
                adjacent,
            )),
        }
    }

    /// Single-head scaled dot-product attention on the selected unit.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_f32(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        queries: usize,
        keys: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => {
                device.attention_f32(query, key, value, queries, keys, head_dim, causal, scale)
            }
            Self::Cpu { .. } => {
                validate_attention(query, key, value, queries, keys, head_dim, scale)?;
                Ok(cpu::attention_f32(
                    query, key, value, queries, keys, head_dim, causal, scale,
                ))
            }
        }
    }

    /// F16 block-scaled F32 GEMV on the selected unit.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f16_block_scaled_f32(
        &self,
        matrix: &[u16],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => {
                device.gemv_f16_block_scaled_f32(matrix, scales, rows, cols, block_size, vector)
            }
            Self::Cpu { .. } => {
                validate_f16_bf16_block_scaled(
                    "gemv_f16_block_scaled_f32",
                    matrix,
                    scales,
                    rows,
                    cols,
                    block_size,
                    vector,
                )?;
                Ok(cpu::gemv_f16_block_scaled_f32(
                    matrix, scales, rows, cols, block_size, vector,
                ))
            }
        }
    }

    /// BF16 block-scaled F32 GEMV on the selected unit.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_bf16_block_scaled_f32(
        &self,
        matrix: &[u16],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => {
                device.gemv_bf16_block_scaled_f32(matrix, scales, rows, cols, block_size, vector)
            }
            Self::Cpu { .. } => {
                validate_f16_bf16_block_scaled(
                    "gemv_bf16_block_scaled_f32",
                    matrix,
                    scales,
                    rows,
                    cols,
                    block_size,
                    vector,
                )?;
                Ok(cpu::gemv_bf16_block_scaled_f32(
                    matrix, scales, rows, cols, block_size, vector,
                ))
            }
        }
    }

    /// Native Q8_0 fused dequantize + GEMV on the selected unit.
    pub fn q8_0_gemv_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q8_0_gemv_f32(blocks, rows, cols, vector),
            Self::Cpu { .. } => {
                validate_q8_0_gemv(blocks, rows, cols, vector)?;
                Ok(cpu::q8_0_gemv_f32(blocks, rows, cols, vector))
            }
        }
    }

    /// Native GGML Q4_0 fused dequantize + GEMV on the selected unit.
    pub fn q4_0_gemv_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q4_0_gemv_f32(blocks, rows, cols, vector),
            Self::Cpu { .. } => {
                validate_ggml_gemv("q4_0_gemv_f32", blocks, rows, cols, vector, 18, 32)?;
                Ok(cpu::ggml_gemv_f32(DType::Q4_0, blocks, rows, cols, vector))
            }
        }
    }

    /// Native GGML Q4_1 fused dequantize + GEMV on the selected unit.
    pub fn q4_1_gemv_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q4_1_gemv_f32(blocks, rows, cols, vector),
            Self::Cpu { .. } => {
                validate_ggml_gemv("q4_1_gemv_f32", blocks, rows, cols, vector, 20, 32)?;
                Ok(cpu::ggml_gemv_f32(DType::Q4_1, blocks, rows, cols, vector))
            }
        }
    }

    /// Native GGML Q4_K fused dequantize + GEMV on the selected unit.
    pub fn q4_k_gemv_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q4_k_gemv_f32(blocks, rows, cols, vector),
            Self::Cpu { .. } => {
                validate_ggml_gemv("q4_k_gemv_f32", blocks, rows, cols, vector, 144, 256)?;
                Ok(cpu::ggml_gemv_f32(DType::Q4_K, blocks, rows, cols, vector))
            }
        }
    }

    /// Native GGML Q6_K fused dequantize + GEMV on the selected unit.
    pub fn q6_k_gemv_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q6_k_gemv_f32(blocks, rows, cols, vector),
            Self::Cpu { .. } => {
                validate_ggml_gemv("q6_k_gemv_f32", blocks, rows, cols, vector, 210, 256)?;
                Ok(cpu::ggml_gemv_f32(DType::Q6_K, blocks, rows, cols, vector))
            }
        }
    }

    /// Batched GGML Q4_0 fused dequantize + GEMM on the selected unit.
    ///
    /// `inputs` is `[tokens, cols]`; output is `[tokens, rows]`. The Metal path
    /// uploads the weight blocks once and dispatches a single GEMM kernel over
    /// all `tokens * rows` outputs; the CPU path loops per-token GEMV.
    pub fn q4_0_gemm_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        inputs: &[f32],
        tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q4_0_gemm_f32(blocks, rows, cols, inputs, tokens),
            Self::Cpu { .. } => {
                validate_ggml_gemm("q4_0_gemm_f32", blocks, rows, cols, inputs, tokens, 18, 32)?;
                Ok(cpu::ggml_gemm_f32(
                    DType::Q4_0,
                    blocks,
                    rows,
                    cols,
                    inputs,
                    tokens,
                ))
            }
        }
    }

    /// Batched GGML Q4_1 fused dequantize + GEMM on the selected unit.
    pub fn q4_1_gemm_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        inputs: &[f32],
        tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q4_1_gemm_f32(blocks, rows, cols, inputs, tokens),
            Self::Cpu { .. } => {
                validate_ggml_gemm("q4_1_gemm_f32", blocks, rows, cols, inputs, tokens, 20, 32)?;
                Ok(cpu::ggml_gemm_f32(
                    DType::Q4_1,
                    blocks,
                    rows,
                    cols,
                    inputs,
                    tokens,
                ))
            }
        }
    }

    /// Batched GGML Q4_K fused dequantize + GEMM on the selected unit.
    pub fn q4_k_gemm_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        inputs: &[f32],
        tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q4_k_gemm_f32(blocks, rows, cols, inputs, tokens),
            Self::Cpu { .. } => {
                validate_ggml_gemm(
                    "q4_k_gemm_f32",
                    blocks,
                    rows,
                    cols,
                    inputs,
                    tokens,
                    144,
                    256,
                )?;
                Ok(cpu::ggml_gemm_f32(
                    DType::Q4_K,
                    blocks,
                    rows,
                    cols,
                    inputs,
                    tokens,
                ))
            }
        }
    }

    /// Batched GGML Q6_K fused dequantize + GEMM on the selected unit.
    pub fn q6_k_gemm_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        inputs: &[f32],
        tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q6_k_gemm_f32(blocks, rows, cols, inputs, tokens),
            Self::Cpu { .. } => {
                validate_ggml_gemm(
                    "q6_k_gemm_f32",
                    blocks,
                    rows,
                    cols,
                    inputs,
                    tokens,
                    210,
                    256,
                )?;
                Ok(cpu::ggml_gemm_f32(
                    DType::Q6_K,
                    blocks,
                    rows,
                    cols,
                    inputs,
                    tokens,
                ))
            }
        }
    }

    /// Batched GGML Q8_0 fused dequantize + GEMM on the selected unit.
    pub fn q8_0_gemm_f32(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        inputs: &[f32],
        tokens: usize,
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.q8_0_gemm_f32(blocks, rows, cols, inputs, tokens),
            Self::Cpu { .. } => {
                validate_ggml_gemm("q8_0_gemm_f32", blocks, rows, cols, inputs, tokens, 34, 32)?;
                Ok(cpu::ggml_gemm_f32(
                    DType::Q8_0,
                    blocks,
                    rows,
                    cols,
                    inputs,
                    tokens,
                ))
            }
        }
    }

    /// Multi-head / grouped-query attention on the selected unit.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_gqa_f32(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        queries: usize,
        keys: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Result<Vec<f32>, MetalError> {
        match self {
            Self::Metal(device) => device.attention_gqa_f32(
                query,
                key,
                value,
                queries,
                keys,
                num_heads,
                num_kv_heads,
                head_dim,
                causal,
                scale,
            ),
            Self::Cpu { .. } => {
                validate_gqa_attention(
                    query,
                    key,
                    value,
                    queries,
                    keys,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    causal,
                    scale,
                )?;
                Ok(cpu::attention_gqa_f32(
                    query,
                    key,
                    value,
                    queries,
                    keys,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    causal,
                    scale,
                ))
            }
        }
    }

    /// F32 vector add with CPU retry if a Metal dispatch fails.
    pub fn vector_add_with_fallback(
        &self,
        a: &[f32],
        b: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_vector_add(a, b)?;
        match self {
            Self::Metal(device) => match device.vector_add(a, b) {
                Ok(value) => Ok(FallbackResult {
                    value,
                    unit: ComputeUnit::Metal,
                }),
                Err(error) => Ok(FallbackResult {
                    value: cpu::vector_add(a, b),
                    unit: ComputeUnit::CpuFallback {
                        reason: error.to_string(),
                    },
                }),
            },
            Self::Cpu { reason } => Ok(FallbackResult {
                value: cpu::vector_add(a, b),
                unit: ComputeUnit::CpuFallback {
                    reason: reason.clone(),
                },
            }),
        }
    }

    /// F32 GEMV with CPU retry if a Metal dispatch fails.
    pub fn gemv_f32_with_fallback(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_gemv(matrix, rows, cols, vector)?;
        match self {
            Self::Metal(device) => match device.gemv_f32(matrix, rows, cols, vector) {
                Ok(value) => Ok(FallbackResult {
                    value,
                    unit: ComputeUnit::Metal,
                }),
                Err(error) => Ok(FallbackResult {
                    value: cpu::gemv_f32(matrix, rows, cols, vector),
                    unit: ComputeUnit::CpuFallback {
                        reason: error.to_string(),
                    },
                }),
            },
            Self::Cpu { reason } => Ok(FallbackResult {
                value: cpu::gemv_f32(matrix, rows, cols, vector),
                unit: ComputeUnit::CpuFallback {
                    reason: reason.clone(),
                },
            }),
        }
    }

    /// F32 matmul with CPU retry if a Metal dispatch fails.
    pub fn matmul_f32_with_fallback(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        rhs: &[f32],
        cols: usize,
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_matmul(lhs, rows, inner, rhs, cols)?;
        match self {
            Self::Metal(device) => match device.matmul_f32(lhs, rows, inner, rhs, cols) {
                Ok(value) => Ok(FallbackResult {
                    value,
                    unit: ComputeUnit::Metal,
                }),
                Err(error) => Ok(FallbackResult {
                    value: cpu::matmul_f32(lhs, rows, inner, rhs, cols),
                    unit: ComputeUnit::CpuFallback {
                        reason: error.to_string(),
                    },
                }),
            },
            Self::Cpu { reason } => Ok(FallbackResult {
                value: cpu::matmul_f32(lhs, rows, inner, rhs, cols),
                unit: ComputeUnit::CpuFallback {
                    reason: reason.clone(),
                },
            }),
        }
    }

    /// F32 softmax with CPU retry if a Metal dispatch fails.
    pub fn softmax_f32_with_fallback(
        &self,
        input: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_softmax(input)?;
        match self {
            Self::Metal(device) => match device.softmax_f32(input) {
                Ok(value) => Ok(FallbackResult {
                    value,
                    unit: ComputeUnit::Metal,
                }),
                Err(error) => Ok(FallbackResult {
                    value: cpu::softmax_f32(input),
                    unit: ComputeUnit::CpuFallback {
                        reason: error.to_string(),
                    },
                }),
            },
            Self::Cpu { reason } => Ok(FallbackResult {
                value: cpu::softmax_f32(input),
                unit: ComputeUnit::CpuFallback {
                    reason: reason.clone(),
                },
            }),
        }
    }

    /// Block F32 dequantize with CPU retry if a Metal dispatch fails.
    pub fn block_dequantize_f32_with_fallback(
        &self,
        values: &[f32],
        scales: &[f32],
        block_size: usize,
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_block_dequantize(values, scales, block_size)?;
        let metal = match self {
            Self::Metal(device) => Some(device.block_dequantize_f32(values, scales, block_size)),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::block_dequantize_f32(values, scales, block_size)
        }))
    }

    /// Fused block-scaled F32 GEMV with CPU retry if a Metal dispatch fails.
    #[allow(clippy::too_many_arguments)]
    pub fn block_scaled_gemv_f32_with_fallback(
        &self,
        matrix: &[f32],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_block_scaled_gemv(matrix, scales, rows, cols, block_size, vector)?;
        let metal = match self {
            Self::Metal(device) => {
                Some(device.block_scaled_gemv_f32(matrix, scales, rows, cols, block_size, vector))
            }
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::block_scaled_gemv_f32(matrix, scales, rows, cols, block_size, vector)
        }))
    }

    /// Fused SiLU-multiply with CPU retry if a Metal dispatch fails.
    pub fn silu_mul_f32_with_fallback(
        &self,
        gate: &[f32],
        up: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_silu_mul(gate, up)?;
        let metal = match self {
            Self::Metal(device) => Some(device.silu_mul_f32(gate, up)),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::silu_mul_f32(gate, up)
        }))
    }

    /// Single-head attention with CPU retry if a Metal dispatch fails.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_f32_with_fallback(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        queries: usize,
        keys: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_attention(query, key, value, queries, keys, head_dim, scale)?;
        let metal = match self {
            Self::Metal(device) => Some(
                device.attention_f32(query, key, value, queries, keys, head_dim, causal, scale),
            ),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::attention_f32(query, key, value, queries, keys, head_dim, causal, scale)
        }))
    }

    /// F16 block-scaled GEMV with CPU retry if a Metal dispatch fails.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f16_block_scaled_f32_with_fallback(
        &self,
        matrix: &[u16],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_f16_bf16_block_scaled(
            "gemv_f16_block_scaled_f32",
            matrix,
            scales,
            rows,
            cols,
            block_size,
            vector,
        )?;
        let metal = match self {
            Self::Metal(device) => Some(
                device.gemv_f16_block_scaled_f32(matrix, scales, rows, cols, block_size, vector),
            ),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::gemv_f16_block_scaled_f32(matrix, scales, rows, cols, block_size, vector)
        }))
    }

    /// BF16 block-scaled GEMV with CPU retry if a Metal dispatch fails.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_bf16_block_scaled_f32_with_fallback(
        &self,
        matrix: &[u16],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block_size: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_f16_bf16_block_scaled(
            "gemv_bf16_block_scaled_f32",
            matrix,
            scales,
            rows,
            cols,
            block_size,
            vector,
        )?;
        let metal = match self {
            Self::Metal(device) => Some(
                device.gemv_bf16_block_scaled_f32(matrix, scales, rows, cols, block_size, vector),
            ),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::gemv_bf16_block_scaled_f32(matrix, scales, rows, cols, block_size, vector)
        }))
    }

    /// Native Q8_0 fused dequantize + GEMV with CPU retry on dispatch failure.
    pub fn q8_0_gemv_f32_with_fallback(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_q8_0_gemv(blocks, rows, cols, vector)?;
        let metal = match self {
            Self::Metal(device) => Some(device.q8_0_gemv_f32(blocks, rows, cols, vector)),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::q8_0_gemv_f32(blocks, rows, cols, vector)
        }))
    }

    /// Native GGML Q4_0 fused dequantize + GEMV with CPU retry on dispatch failure.
    pub fn q4_0_gemv_f32_with_fallback(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_ggml_gemv("q4_0_gemv_f32", blocks, rows, cols, vector, 18, 32)?;
        let metal = match self {
            Self::Metal(device) => Some(device.q4_0_gemv_f32(blocks, rows, cols, vector)),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::ggml_gemv_f32(DType::Q4_0, blocks, rows, cols, vector)
        }))
    }

    /// Native GGML Q4_1 fused dequantize + GEMV with CPU retry on dispatch failure.
    pub fn q4_1_gemv_f32_with_fallback(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_ggml_gemv("q4_1_gemv_f32", blocks, rows, cols, vector, 20, 32)?;
        let metal = match self {
            Self::Metal(device) => Some(device.q4_1_gemv_f32(blocks, rows, cols, vector)),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::ggml_gemv_f32(DType::Q4_1, blocks, rows, cols, vector)
        }))
    }

    /// Native GGML Q4_K fused dequantize + GEMV with CPU retry on dispatch failure.
    pub fn q4_k_gemv_f32_with_fallback(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_ggml_gemv("q4_k_gemv_f32", blocks, rows, cols, vector, 144, 256)?;
        let metal = match self {
            Self::Metal(device) => Some(device.q4_k_gemv_f32(blocks, rows, cols, vector)),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::ggml_gemv_f32(DType::Q4_K, blocks, rows, cols, vector)
        }))
    }

    /// Native GGML Q6_K fused dequantize + GEMV with CPU retry on dispatch failure.
    pub fn q6_k_gemv_f32_with_fallback(
        &self,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_ggml_gemv("q6_k_gemv_f32", blocks, rows, cols, vector, 210, 256)?;
        let metal = match self {
            Self::Metal(device) => Some(device.q6_k_gemv_f32(blocks, rows, cols, vector)),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::ggml_gemv_f32(DType::Q6_K, blocks, rows, cols, vector)
        }))
    }

    /// Multi-head / grouped-query attention with CPU retry on dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_gqa_f32_with_fallback(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        queries: usize,
        keys: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        validate_gqa_attention(
            query,
            key,
            value,
            queries,
            keys,
            num_heads,
            num_kv_heads,
            head_dim,
            causal,
            scale,
        )?;
        let metal = match self {
            Self::Metal(device) => Some(device.attention_gqa_f32(
                query,
                key,
                value,
                queries,
                keys,
                num_heads,
                num_kv_heads,
                head_dim,
                causal,
                scale,
            )),
            Self::Cpu { .. } => None,
        };
        Ok(fallback_outcome(self, metal, || {
            cpu::attention_gqa_f32(
                query,
                key,
                value,
                queries,
                keys,
                num_heads,
                num_kv_heads,
                head_dim,
                causal,
                scale,
            )
        }))
    }
}

fn fallback_outcome<T>(
    backend: &MetalBackend,
    metal: Option<Result<T, MetalError>>,
    cpu: impl FnOnce() -> T,
) -> FallbackResult<T> {
    match (backend, metal) {
        (MetalBackend::Metal(_), Some(Ok(value))) => FallbackResult {
            value,
            unit: ComputeUnit::Metal,
        },
        (MetalBackend::Metal(_), Some(Err(error))) => FallbackResult {
            value: cpu(),
            unit: ComputeUnit::CpuFallback {
                reason: error.to_string(),
            },
        },
        (MetalBackend::Cpu { reason }, _) => FallbackResult {
            value: cpu(),
            unit: ComputeUnit::CpuFallback {
                reason: reason.clone(),
            },
        },
        (MetalBackend::Metal(_), None) => {
            unreachable!("Metal backend must supply a Metal attempt")
        }
    }
}

/// Runtime policy for routing eligible `forward` operations to Metal.
///
/// The crate exposes no `metal` Cargo feature; this runtime toggle works on all
/// targets. On non-macOS builds the device probe fails once, is cached, and all
/// eligible calls stay on the scalar CPU path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalAcceleration {
    /// Route eligible large operations to Metal when a device opens; otherwise
    /// use the existing scalar CPU path. This is the default.
    Auto,
    /// Keep eligible operations on the scalar CPU path.
    CpuOnly,
}

/// Minimum multiply-add count (`rows * cols`) for routing a `forward` matvec to
/// Metal.
pub const FORWARD_MATVEC_MIN_MACS: usize = 1 << 20;

/// Minimum multiply-add count (`rows * inner * cols`) for routing a `forward`
/// matmul to Metal.
pub const FORWARD_MATMUL_MIN_MACS: usize = 1 << 20;

/// Minimum element count for routing `forward::softmax` to Metal.
pub const FORWARD_SOFTMAX_MIN_LEN: usize = 4096;

/// Minimum multiply-add count (`queries * keys * num_heads * head_dim`) for
/// routing a `forward::Attention` cached step to Metal GQA attention.
pub const FORWARD_GQA_ATTENTION_MIN_MACS: usize = 1 << 20;

/// GGML block formats with native Metal fused dequantize + GEMV kernels.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlGemvFormat {
    Q4_0,
    Q4_1,
    Q4_K,
    Q6_K,
}

impl GgmlGemvFormat {
    /// Stable lowercase format identifier for diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q4_K => "q4_k",
            Self::Q6_K => "q6_k",
        }
    }

    /// Packed bytes per GGML block (same values as `tensors::DType::block_bytes`).
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q4_K => 144,
            Self::Q6_K => 210,
        }
    }

    /// Logical elements per GGML block (same values as `tensors::DType::block_elements`).
    pub fn block_elements(self) -> usize {
        match self {
            Self::Q4_0 | Self::Q4_1 => 32,
            Self::Q4_K | Self::Q6_K => 256,
        }
    }

    /// Map a `tensors::DType` to a supported Metal fused GEMV format.
    pub fn from_dtype(dtype: DType) -> Option<Self> {
        match dtype {
            DType::Q4_0 => Some(Self::Q4_0),
            DType::Q4_1 => Some(Self::Q4_1),
            DType::Q4_K => Some(Self::Q4_K),
            DType::Q6_K => Some(Self::Q6_K),
            _ => None,
        }
    }

    /// Corresponding `tensors::DType`.
    pub fn dtype(self) -> DType {
        match self {
            Self::Q4_0 => DType::Q4_0,
            Self::Q4_1 => DType::Q4_1,
            Self::Q4_K => DType::Q4_K,
            Self::Q6_K => DType::Q6_K,
        }
    }
}

/// Default multiply-add threshold (`rows * cols`) for
/// [`metal_forward_ggml_gemv`]; callers may pass a different threshold to that
/// helper.
pub const FORWARD_GGML_GEMV_MIN_MACS: usize = 1 << 20;

/// Minimum vector length for routing `forward::rms_norm` to Metal.
pub const FORWARD_RMS_NORM_MIN_LEN: usize = 1024;

/// Minimum vector length for routing `forward::layer_norm` to Metal.
pub const FORWARD_LAYER_NORM_MIN_LEN: usize = 1024;

/// Minimum RoPE element-pair count (`seq_len * num_heads * rotary_dim / 2`)
/// for routing `forward::Rope` to Metal.
pub const FORWARD_ROPE_MIN_PAIRS: usize = 1024;

/// Minimum element count for routing activation/SiLU-gate work to Metal.
pub const FORWARD_ACTIVATION_MIN_LEN: usize = 4096;

/// Per-thread counters describing how eligible `forward` calls were dispatched.
///
/// [`forward_metal_stats`] reports these for the calling thread;
/// [`reset_forward_metal_state`] clears them (and the cached device).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ForwardMetalStats {
    /// Eligible operations executed on the Metal GPU.
    pub metal: u64,
    /// Operations below the routing threshold, left on the CPU.
    pub cpu_small: u64,
    /// Eligible operations left on the CPU because the policy was
    /// [`MetalAcceleration::CpuOnly`] or `BITINF_METAL` disabled Metal.
    pub cpu_disabled: u64,
    /// Eligible operations left on the CPU because the Metal device could not
    /// be opened (reported once per thread and cached afterwards).
    pub cpu_unavailable: u64,
    /// Eligible operations that attempted Metal but returned an error (kernel
    /// input validation or GPU dispatch) and fell back to the CPU scalar path.
    pub cpu_fallback: u64,
}

#[allow(clippy::large_enum_variant)]
enum CachedMetal {
    NotOpened,
    Open(MetalDevice),
    Unavailable(String),
}

struct ForwardMetalState {
    device: CachedMetal,
    stats: ForwardMetalStats,
    last_error: Option<String>,
}

const EMPTY_FORWARD_METAL_STATS: ForwardMetalStats = ForwardMetalStats {
    metal: 0,
    cpu_small: 0,
    cpu_disabled: 0,
    cpu_unavailable: 0,
    cpu_fallback: 0,
};

thread_local! {
    static METAL_ACCELERATION: Cell<MetalAcceleration> = const { Cell::new(MetalAcceleration::Auto) };
    static FORWARD_METAL: RefCell<ForwardMetalState> = const {
        RefCell::new(ForwardMetalState {
            device: CachedMetal::NotOpened,
            stats: EMPTY_FORWARD_METAL_STATS,
            last_error: None,
        })
    };
}

/// Set this thread's Metal acceleration policy and return the previous thread
/// setting.
///
/// The setting is thread-local and starts as [`MetalAcceleration::Auto`]; the
/// `BITINF_METAL` environment variable can still force the CPU for every thread
/// (see [`metal_acceleration`]).
pub fn set_metal_acceleration(policy: MetalAcceleration) -> MetalAcceleration {
    METAL_ACCELERATION.with(|cell| cell.replace(policy))
}

/// Effective Metal acceleration policy for the calling thread.
///
/// `BITINF_METAL=off`, `0`, `false`, `cpu`, `disable`, or `disabled`
/// (case-insensitive, surrounding whitespace ignored) forces
/// [`MetalAcceleration::CpuOnly`] regardless of the thread setting. Any other
/// value, or an unset variable, defers to [`set_metal_acceleration`].
pub fn metal_acceleration() -> MetalAcceleration {
    let configured = METAL_ACCELERATION.with(Cell::get);
    if std::env::var("BITINF_METAL")
        .ok()
        .is_some_and(|value| env_disables_metal(&value))
    {
        MetalAcceleration::CpuOnly
    } else {
        configured
    }
}

fn env_disables_metal(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "cpu" | "disable" | "disabled"
    )
}

/// Snapshot of the calling thread's `forward` Metal dispatch counters.
pub fn forward_metal_stats() -> ForwardMetalStats {
    FORWARD_METAL.with(|state| state.borrow().stats)
}

/// Clear the calling thread's dispatch counters, last fallback error, and
/// cached Metal device so the next eligible call probes Metal again.
pub fn reset_forward_metal_state() {
    FORWARD_METAL.with(|state| {
        let mut state = state.borrow_mut();
        state.device = CachedMetal::NotOpened;
        state.stats = EMPTY_FORWARD_METAL_STATS;
        state.last_error = None;
    });
}

/// The most recent Metal open/dispatch error that caused a CPU fallback on this
/// thread, if any, since the last [`reset_forward_metal_state`].
pub fn last_forward_metal_error() -> Option<String> {
    FORWARD_METAL.with(|state| state.borrow().last_error.clone())
}

fn dispatch_forward<T>(
    eligible: bool,
    operation: impl FnOnce(&MetalDevice) -> Result<T, MetalError>,
) -> Option<T> {
    FORWARD_METAL.with(|state| {
        let mut state = state.borrow_mut();
        if !eligible {
            state.stats.cpu_small += 1;
            return None;
        }
        if metal_acceleration() == MetalAcceleration::CpuOnly {
            state.stats.cpu_disabled += 1;
            return None;
        }
        if matches!(&state.device, CachedMetal::NotOpened) {
            match MetalDevice::new() {
                Ok(device) => state.device = CachedMetal::Open(device),
                Err(error) => {
                    let message = error.to_string();
                    state.last_error = Some(message.clone());
                    state.device = CachedMetal::Unavailable(message);
                }
            }
        }
        let unavailable_reason = match &state.device {
            CachedMetal::Unavailable(reason) => Some(reason.clone()),
            _ => None,
        };
        if let Some(reason) = unavailable_reason {
            state.stats.cpu_unavailable += 1;
            state.last_error = Some(reason);
            return None;
        }
        let result = match &state.device {
            CachedMetal::Open(device) => Some(operation(device)),
            _ => None,
        };
        match result {
            Some(Ok(value)) => {
                state.stats.metal += 1;
                Some(value)
            }
            Some(Err(error)) => {
                state.last_error = Some(error.to_string());
                state.stats.cpu_fallback += 1;
                None
            }
            None => None,
        }
    })
}

/// Try the Metal GEMV kernel for a `forward` matvec when the shape is large
/// enough and acceleration is enabled. `None` means the caller should run its
/// scalar CPU path (small shape, disabled policy, unavailable device, or a
/// failed dispatch); stats record which reason applied.
pub(crate) fn metal_forward_matvec(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    vector: &[f32],
) -> Option<Vec<f32>> {
    let elements = rows.checked_mul(cols);
    let eligible = elements.is_some_and(|elements| {
        elements == matrix.len() && vector.len() == cols && elements >= FORWARD_MATVEC_MIN_MACS
    });
    dispatch_forward(eligible, |device| {
        device.gemv_f32(matrix, rows, cols, vector)
    })
}

/// Try the Metal matmul kernel for a `forward` matrix product when the shape is
/// large enough and acceleration is enabled; `None` asks the caller to run its
/// scalar CPU path and records why in the thread stats.
pub(crate) fn metal_forward_matmul(
    lhs: &[f32],
    rows: usize,
    inner: usize,
    rhs: &[f32],
    cols: usize,
) -> Option<Vec<f32>> {
    let lhs_elements = rows.checked_mul(inner);
    let rhs_elements = inner.checked_mul(cols);
    let work = lhs_elements.and_then(|elements| elements.checked_mul(cols));
    let eligible = matches!(
        (lhs_elements, rhs_elements, work),
        (Some(lhs_elements), Some(rhs_elements), Some(work))
            if lhs.len() == lhs_elements
                && rhs.len() == rhs_elements
                && work >= FORWARD_MATMUL_MIN_MACS
    );
    dispatch_forward(eligible, |device| {
        device.matmul_f32(lhs, rows, inner, rhs, cols)
    })
}

/// Try the Metal softmax kernel for a `forward::softmax` call when the vector
/// is long enough and acceleration is enabled; `None` asks the caller to run
/// its scalar CPU path and records why in the thread stats.
pub(crate) fn metal_forward_softmax(input: &[f32]) -> Option<Vec<f32>> {
    dispatch_forward(input.len() >= FORWARD_SOFTMAX_MIN_LEN, |device| {
        device.softmax_f32(input)
    })
}

/// Try the Metal GQA attention kernel for a `forward` cached-attention call
/// when the shape is large enough and acceleration is enabled; `None` asks the
/// caller to run its scalar CPU path and records why in the thread stats.
#[allow(clippy::too_many_arguments)]
pub(crate) fn metal_forward_gqa_attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    queries: usize,
    keys: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    scale: f32,
) -> Option<Vec<f32>> {
    let query_len = queries
        .checked_mul(num_heads)
        .and_then(|rows| rows.checked_mul(head_dim));
    let kv_len = keys
        .checked_mul(num_kv_heads)
        .and_then(|rows| rows.checked_mul(head_dim));
    let shapes_match = num_heads != 0
        && num_kv_heads != 0
        && num_heads.is_multiple_of(num_kv_heads)
        && query_len == Some(query.len())
        && kv_len == Some(key.len())
        && key.len() == value.len()
        && (!causal || queries <= keys);
    let macs = queries
        .checked_mul(keys)
        .and_then(|work| work.checked_mul(num_heads))
        .and_then(|work| work.checked_mul(head_dim));
    let eligible = shapes_match && macs.is_some_and(|work| work >= FORWARD_GQA_ATTENTION_MIN_MACS);
    dispatch_forward(eligible, |device| {
        device.attention_gqa_f32(
            query,
            key,
            value,
            queries,
            keys,
            num_heads,
            num_kv_heads,
            head_dim,
            causal,
            scale,
        )
    })
}

/// Try a native Metal fused GGML dequantize + GEMV for `format` when
/// `rows * cols >= min_macs` and the thread-local acceleration policy/device
/// cache allows it. Returns `None` when the caller should run its scalar CPU
/// path (below threshold, disabled, unavailable, or dispatch error); the
/// reason is counted in [`forward_metal_stats`] like the other forward
/// helpers. [`FORWARD_GGML_GEMV_MIN_MACS`] is the suggested default threshold.
pub fn metal_forward_ggml_gemv(
    format: GgmlGemvFormat,
    blocks: &[u8],
    rows: usize,
    cols: usize,
    vector: &[f32],
    min_macs: usize,
) -> Option<Vec<f32>> {
    let eligible = rows.checked_mul(cols).is_some_and(|work| work >= min_macs);
    dispatch_forward(eligible, |device| match format {
        GgmlGemvFormat::Q4_0 => device.q4_0_gemv_f32(blocks, rows, cols, vector),
        GgmlGemvFormat::Q4_1 => device.q4_1_gemv_f32(blocks, rows, cols, vector),
        GgmlGemvFormat::Q4_K => device.q4_k_gemv_f32(blocks, rows, cols, vector),
        GgmlGemvFormat::Q6_K => device.q6_k_gemv_f32(blocks, rows, cols, vector),
    })
}

/// Try the Metal RMSNorm kernel for a `forward::rms_norm` call when the vector
/// meets [`FORWARD_RMS_NORM_MIN_LEN`] and acceleration is enabled; `None` asks
/// the caller to run its scalar CPU path and records why in the thread stats.
pub(crate) fn metal_forward_rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Option<Vec<f32>> {
    let eligible = input.len() >= FORWARD_RMS_NORM_MIN_LEN
        && input.len() == weight.len()
        && eps.is_finite()
        && eps > 0.0;
    dispatch_forward(eligible, |device| device.rms_norm_f32(input, weight, eps))
}

/// Try the Metal LayerNorm kernel for a `forward::layer_norm` call when the
/// vector meets [`FORWARD_LAYER_NORM_MIN_LEN`] and acceleration is enabled;
/// `None` asks the caller to run its scalar CPU path.
pub(crate) fn metal_forward_layer_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Option<Vec<f32>> {
    let eligible = input.len() >= FORWARD_LAYER_NORM_MIN_LEN
        && input.len() == weight.len()
        && bias.len() == input.len()
        && eps.is_finite()
        && eps > 0.0;
    dispatch_forward(eligible, |device| {
        device.layer_norm_f32(input, weight, bias, eps)
    })
}

/// Try the Metal in-place RoPE kernel for a `forward::Rope` call when the pair
/// count meets [`FORWARD_ROPE_MIN_PAIRS`] and acceleration is enabled; `None`
/// asks the caller to run its scalar CPU path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn metal_forward_rope(
    input: &[f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    base: f32,
    start_position: usize,
    adjacent: bool,
) -> Option<Vec<f32>> {
    let valid = num_heads > 0
        && head_dim > 0
        && rotary_dim > 0
        && rotary_dim <= head_dim
        && rotary_dim.is_multiple_of(2)
        && base.is_finite()
        && base > 0.0
        && !input.is_empty();
    let per_token = num_heads.checked_mul(head_dim);
    let seq_len = per_token.and_then(|per_token| {
        if per_token > 0 && input.len().is_multiple_of(per_token) {
            Some(input.len() / per_token)
        } else {
            None
        }
    });
    let total_pairs = if valid {
        seq_len
            .and_then(|seq| seq.checked_mul(num_heads))
            .and_then(|heads| heads.checked_mul(rotary_dim / 2))
    } else {
        None
    };
    let eligible = valid && total_pairs.is_some_and(|pairs| pairs >= FORWARD_ROPE_MIN_PAIRS);
    dispatch_forward(eligible, |device| {
        device.rope_f32(
            input,
            num_heads,
            head_dim,
            rotary_dim,
            base,
            start_position,
            adjacent,
        )
    })
}

/// Try the Metal element-wise SiLU kernel for a `forward::Activation`/MLP call
/// when the slice meets [`FORWARD_ACTIVATION_MIN_LEN`]; `None` asks the caller
/// to run its scalar activation loop.
pub(crate) fn metal_forward_silu(input: &[f32]) -> Option<Vec<f32>> {
    dispatch_forward(input.len() >= FORWARD_ACTIVATION_MIN_LEN, |device| {
        device.silu_f32(input)
    })
}

/// Try the Metal fused SiLU-gate kernel for a `forward::GatedFfn` call when the
/// hidden slice meets [`FORWARD_ACTIVATION_MIN_LEN`]; `None` asks the caller to
/// run its scalar `silu(gate) * up` loop.
pub(crate) fn metal_forward_silu_mul(gate: &[f32], up: &[f32]) -> Option<Vec<f32>> {
    let eligible = gate.len() >= FORWARD_ACTIVATION_MIN_LEN && gate.len() == up.len();
    dispatch_forward(eligible, |device| device.silu_mul_f32(gate, up))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acceleration_policy_switch_and_env_parser() {
        reset_forward_metal_state();
        let previous = set_metal_acceleration(MetalAcceleration::CpuOnly);
        assert_eq!(
            METAL_ACCELERATION.with(Cell::get),
            MetalAcceleration::CpuOnly
        );
        let previous_again = set_metal_acceleration(previous);
        assert_eq!(previous_again, MetalAcceleration::CpuOnly);
        for disabled in ["off", "0", "false", "cpu", "disable", "disabled", " OFF "] {
            assert!(
                env_disables_metal(disabled),
                "{disabled:?} must disable Metal"
            );
        }
        for enabled in ["1", "on", "true", "auto", "", "gpu"] {
            assert!(
                !env_disables_metal(enabled),
                "{enabled:?} must not disable Metal"
            );
        }
        reset_forward_metal_state();
        assert_eq!(forward_metal_stats(), ForwardMetalStats::default());
        assert_eq!(last_forward_metal_error(), None);
    }

    /// Deterministic pseudo-random F32 values in approximately `[-1.75, 1.75]`.
    fn seeded(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            out.push((unit * 2.0 - 1.0) * 1.75);
        }
        out
    }

    /// Deterministic finite F16 bit patterns covering subnormal-free exponents
    /// from 2^-7 through 2^0 with random signs and mantissas.
    fn seeded_f16_bits(seed: u64, len: usize) -> Vec<u16> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let raw = (state >> 40) as u16;
            let sign = raw & 0x8000;
            let exponent = 8 + ((raw >> 10) & 0x07);
            let mantissa = raw & 0x03ff;
            out.push(sign | (exponent << 10) | mantissa);
        }
        out
    }

    /// BF16 bits (truncated from finite seeded F32 values).
    fn seeded_bf16_bits(seed: u64, len: usize) -> Vec<u16> {
        seeded(seed, len)
            .into_iter()
            .map(|value| (value.to_bits() >> 16) as u16)
            .collect()
    }

    /// Deterministic Q8_0 blocks: 2-byte little-endian F16 scale in [2^-5, 2^-4)
    /// followed by 32 pseudo-random signed bytes.
    fn seeded_q8_0_blocks(seed: u64, rows: usize, cols: usize) -> Vec<u8> {
        let block_count = rows * (cols / 32);
        let mut state = seed;
        let mut out = Vec::with_capacity(block_count * 34);
        for _ in 0..block_count {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let scale_bits: u16 = 0x2800 | (((state >> 40) as u16) & 0x03ff);
            out.extend_from_slice(&scale_bits.to_le_bytes());
            for _ in 0..32 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                out.push((state >> 56) as u8);
            }
        }
        out
    }

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    /// Deterministic valid GGML blocks with finite F16 scales for each format.
    fn seeded_ggml_blocks(seed: u64, format: GgmlGemvFormat, rows: usize, cols: usize) -> Vec<u8> {
        let block_bytes = format.block_bytes();
        let block_elements = format.block_elements();
        let block_count = rows * (cols / block_elements);
        let mut state = seed;
        let mut out = Vec::with_capacity(block_count * block_bytes);
        for _ in 0..block_count {
            match format {
                GgmlGemvFormat::Q4_0 => {
                    lcg_next(&mut state);
                    let d = 0x2800u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    for _ in 0..16 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                GgmlGemvFormat::Q4_1 => {
                    lcg_next(&mut state);
                    let d = 0x2800u16 | (((state >> 40) as u16) & 0x03ff);
                    lcg_next(&mut state);
                    let sign = (((state >> 41) as u16) & 1) << 15;
                    let m = sign | 0x2c00u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    out.extend_from_slice(&m.to_le_bytes());
                    for _ in 0..16 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                GgmlGemvFormat::Q4_K => {
                    lcg_next(&mut state);
                    let d = 0x2800u16 | (((state >> 40) as u16) & 0x03ff);
                    lcg_next(&mut state);
                    let dmin = 0x2000u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                    out.extend_from_slice(&dmin.to_le_bytes());
                    for _ in 0..12 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    for _ in 0..128 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                }
                GgmlGemvFormat::Q6_K => {
                    for _ in 0..128 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    for _ in 0..64 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    for _ in 0..16 {
                        lcg_next(&mut state);
                        out.push((state >> 56) as u8);
                    }
                    lcg_next(&mut state);
                    let d = 0x2800u16 | (((state >> 40) as u16) & 0x03ff);
                    out.extend_from_slice(&d.to_le_bytes());
                }
            }
        }
        out
    }

    /// Independent reference: decode every block with the crate's
    /// `tensors::dequantize_block` codec, then dot with the shared vector in
    /// ascending column order (vector is reused for every row).
    fn reference_ggml_gemv(
        format: GgmlGemvFormat,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Vec<f32> {
        use crate::tensors::dequantize_block;
        let dtype = format.dtype();
        let block_elements = dtype.block_elements();
        let block_bytes = dtype.block_bytes();
        let blocks_per_row = cols / block_elements;
        let mut decoded = vec![0.0f32; block_elements];
        let mut out = Vec::with_capacity(rows);
        for row in 0..rows {
            let mut acc = 0.0f32;
            for block_index in 0..blocks_per_row {
                let block_start = (row * blocks_per_row + block_index) * block_bytes;
                dequantize_block(
                    dtype,
                    &blocks[block_start..block_start + block_bytes],
                    &mut decoded,
                )
                .unwrap();
                let vector_base = block_index * block_elements;
                for (value, weight) in decoded
                    .iter()
                    .zip(&vector[vector_base..vector_base + block_elements])
                {
                    acc += value * weight;
                }
            }
            out.push(acc);
        }
        out
    }

    fn backend_ggml_gemv(
        backend: &MetalBackend,
        format: GgmlGemvFormat,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match format {
            GgmlGemvFormat::Q4_0 => backend.q4_0_gemv_f32(blocks, rows, cols, vector),
            GgmlGemvFormat::Q4_1 => backend.q4_1_gemv_f32(blocks, rows, cols, vector),
            GgmlGemvFormat::Q4_K => backend.q4_k_gemv_f32(blocks, rows, cols, vector),
            GgmlGemvFormat::Q6_K => backend.q6_k_gemv_f32(blocks, rows, cols, vector),
        }
    }

    fn backend_ggml_gemv_with_fallback(
        backend: &MetalBackend,
        format: GgmlGemvFormat,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, MetalError> {
        match format {
            GgmlGemvFormat::Q4_0 => backend.q4_0_gemv_f32_with_fallback(blocks, rows, cols, vector),
            GgmlGemvFormat::Q4_1 => backend.q4_1_gemv_f32_with_fallback(blocks, rows, cols, vector),
            GgmlGemvFormat::Q4_K => backend.q4_k_gemv_f32_with_fallback(blocks, rows, cols, vector),
            GgmlGemvFormat::Q6_K => backend.q6_k_gemv_f32_with_fallback(blocks, rows, cols, vector),
        }
    }

    #[cfg(target_os = "macos")]
    fn device_ggml_gemv(
        device: &MetalDevice,
        format: GgmlGemvFormat,
        blocks: &[u8],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        match format {
            GgmlGemvFormat::Q4_0 => device.q4_0_gemv_f32(blocks, rows, cols, vector),
            GgmlGemvFormat::Q4_1 => device.q4_1_gemv_f32(blocks, rows, cols, vector),
            GgmlGemvFormat::Q4_K => device.q4_k_gemv_f32(blocks, rows, cols, vector),
            GgmlGemvFormat::Q6_K => device.q6_k_gemv_f32(blocks, rows, cols, vector),
        }
    }

    /// Assert `|gpu - cpu| <= atol + rtol * |cpu|` and return the max abs diff.
    fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, what: &str) -> f32 {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{what}: output length mismatch (gpu {}, cpu {})",
            actual.len(),
            expected.len()
        );
        let mut max_diff = 0.0f32;
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let diff = (actual - expected).abs();
            max_diff = max_diff.max(diff);
            let tolerance = atol + rtol * expected.abs();
            assert!(
                actual.is_finite(),
                "{what}[{index}]: non-finite GPU output {actual}"
            );
            assert!(
                diff <= tolerance,
                "{what}[{index}]: gpu={actual} cpu={expected} diff={diff:e} tolerance={tolerance:e} (atol={atol:e}, rtol={rtol:e})"
            );
        }
        max_diff
    }

    #[cfg(target_os = "macos")]
    fn gpu() -> MetalDevice {
        let device = MetalDevice::new().expect(
            "GPU-vs-CPU parity tests on macOS require the host's system-default Metal device",
        );
        let info = device.info();
        assert!(!info.name.is_empty(), "Metal device name must not be empty");
        assert!(info.max_buffer_length > 0);
        assert!(info.max_threads_per_threadgroup > 0);
        device
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_device_reports_host_gpu() {
        let device = gpu();
        let info = device.info();
        println!(
            "metal device: name={:?} max_buffer_length={} max_threads_per_threadgroup={}",
            info.name, info.max_buffer_length, info.max_threads_per_threadgroup
        );
        assert_eq!(info.name, device.info().name);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_vector_add_matches_cpu() {
        let device = gpu();
        let mut worst = 0.0f32;
        for (case, len) in [1usize, 7, 257, 4097, 65537].into_iter().enumerate() {
            let a = seeded(0x11 + case as u64, len);
            let b = seeded(0x99 + case as u64, len);
            let actual = device.vector_add(&a, &b).expect("Metal vector_add");
            let expected = cpu::vector_add(&a, &b);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-6,
                0.0,
                &format!("vector_add len={len}"),
            );
            worst = worst.max(max_diff);
            println!("vector_add len={len}: max_abs_diff={max_diff:e}");
        }
        println!("vector_add worst max_abs_diff={worst:e} (atol=1e-6, rtol=0)");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_gemv_f32_matches_cpu() {
        let device = gpu();
        let mut worst = 0.0f32;
        for (case, (rows, cols)) in [(1usize, 1usize), (5, 37), (64, 257), (3, 4096)]
            .into_iter()
            .enumerate()
        {
            let matrix = seeded(0x200 + case as u64, rows * cols);
            let vector = seeded(0x300 + case as u64, cols);
            let actual = device
                .gemv_f32(&matrix, rows, cols, &vector)
                .expect("Metal gemv_f32");
            let expected = cpu::gemv_f32(&matrix, rows, cols, &vector);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!("gemv rows={rows} cols={cols}"),
            );
            worst = worst.max(max_diff);
            println!("gemv rows={rows} cols={cols}: max_abs_diff={max_diff:e}");
        }
        println!("gemv worst max_abs_diff={worst:e} (atol=1e-4, rtol=1e-4)");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_matmul_f32_matches_cpu() {
        let device = gpu();
        let mut worst = 0.0f32;
        for (case, (rows, inner, cols)) in [
            (1usize, 1usize, 1usize),
            (3, 5, 4),
            (17, 33, 9),
            (32, 256, 64),
        ]
        .into_iter()
        .enumerate()
        {
            let lhs = seeded(0x400 + case as u64, rows * inner);
            let rhs = seeded(0x500 + case as u64, inner * cols);
            let actual = device
                .matmul_f32(&lhs, rows, inner, &rhs, cols)
                .expect("Metal matmul_f32");
            let expected = cpu::matmul_f32(&lhs, rows, inner, &rhs, cols);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!("matmul {rows}x{inner}x{cols}"),
            );
            worst = worst.max(max_diff);
            println!("matmul {rows}x{inner}x{cols}: max_abs_diff={max_diff:e}");
        }
        println!("matmul worst max_abs_diff={worst:e} (atol=1e-4, rtol=1e-4)");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_softmax_f32_matches_cpu() {
        let device = gpu();
        let mut worst = 0.0f32;
        for (case, len) in [1usize, 2, 7, 128, 2048].into_iter().enumerate() {
            // Spread values over roughly [-60, 60] so max-subtraction stability
            // is exercised, not just near-zero inputs.
            let input: Vec<f32> = seeded(0x600 + case as u64, len)
                .into_iter()
                .enumerate()
                .map(|(index, value)| value * 7.0 + (index % 13) as f32 * 3.0 - 18.0)
                .collect();
            let actual = device.softmax_f32(&input).expect("Metal softmax_f32");
            let expected = cpu::softmax_f32(&input);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-5,
                1e-4,
                &format!("softmax len={len}"),
            );
            let sum: f32 = actual.iter().sum();
            assert!(
                (sum - 1.0).abs() <= 1e-4,
                "softmax len={len}: probabilities sum to {sum}"
            );
            worst = worst.max(max_diff);
            println!("softmax len={len}: max_abs_diff={max_diff:e} sum={sum:e}");
        }
        println!("softmax worst max_abs_diff={worst:e} (atol=1e-5, rtol=1e-4)");
    }

    #[test]
    fn forced_cpu_backend_runs_all_ops_and_records_reason() {
        let backend = MetalBackend::cpu("forced-cpu-test");
        assert_eq!(
            backend.unit(),
            ComputeUnit::CpuFallback {
                reason: "forced-cpu-test".to_string()
            }
        );
        assert!(backend.metal_device().is_none());
        assert_eq!(backend.fallback_reason(), Some("forced-cpu-test"));

        let a = seeded(1, 65);
        let b = seeded(2, 65);
        assert_eq!(backend.vector_add(&a, &b).unwrap(), cpu::vector_add(&a, &b));
        let result = backend.vector_add_with_fallback(&a, &b).unwrap();
        assert_eq!(
            result.unit,
            ComputeUnit::CpuFallback {
                reason: "forced-cpu-test".to_string()
            }
        );
        assert_eq!(result.value, cpu::vector_add(&a, &b));

        let matrix = seeded(3, 7 * 65);
        let vector = seeded(4, 65);
        assert_eq!(
            backend.gemv_f32(&matrix, 7, 65, &vector).unwrap(),
            cpu::gemv_f32(&matrix, 7, 65, &vector)
        );
        let result = backend
            .gemv_f32_with_fallback(&matrix, 7, 65, &vector)
            .unwrap();
        assert_eq!(
            result.unit,
            ComputeUnit::CpuFallback {
                reason: "forced-cpu-test".to_string()
            }
        );
        assert_eq!(result.value, cpu::gemv_f32(&matrix, 7, 65, &vector));

        let lhs = seeded(5, 7 * 65);
        let rhs = seeded(6, 65 * 9);
        assert_eq!(
            backend.matmul_f32(&lhs, 7, 65, &rhs, 9).unwrap(),
            cpu::matmul_f32(&lhs, 7, 65, &rhs, 9)
        );
        let result = backend
            .matmul_f32_with_fallback(&lhs, 7, 65, &rhs, 9)
            .unwrap();
        assert_eq!(
            result.unit,
            ComputeUnit::CpuFallback {
                reason: "forced-cpu-test".to_string()
            }
        );
        assert_eq!(result.value, cpu::matmul_f32(&lhs, 7, 65, &rhs, 9));

        let input = seeded(7, 129);
        assert_eq!(
            backend.softmax_f32(&input).unwrap(),
            cpu::softmax_f32(&input)
        );
        let result = backend.softmax_f32_with_fallback(&input).unwrap();
        assert_eq!(
            result.unit,
            ComputeUnit::CpuFallback {
                reason: "forced-cpu-test".to_string()
            }
        );
        assert_eq!(result.value, cpu::softmax_f32(&input));
    }

    #[test]
    fn invalid_shapes_and_non_finite_softmax_are_typed_errors() {
        for backend in [MetalBackend::cpu("typed-error-test"), MetalBackend::open()] {
            assert!(matches!(
                backend.vector_add(&[], &[]),
                Err(MetalError::Shape {
                    operation: "vector_add",
                    ..
                })
            ));
            assert!(matches!(
                backend.vector_add(&[1.0], &[1.0, 2.0]),
                Err(MetalError::Shape {
                    operation: "vector_add",
                    ..
                })
            ));
            assert!(matches!(
                backend.gemv_f32(&[], 0, 4, &[]),
                Err(MetalError::Shape {
                    operation: "gemv_f32",
                    ..
                })
            ));
            assert!(matches!(
                backend.gemv_f32(&[0.0; 6], 2, 3, &[1.0; 2]),
                Err(MetalError::Shape {
                    operation: "gemv_f32",
                    ..
                })
            ));
            assert!(matches!(
                backend.gemv_f32(&[], usize::MAX, 2, &[]),
                Err(MetalError::Shape {
                    operation: "gemv_f32",
                    ..
                })
            ));
            assert!(matches!(
                backend.matmul_f32(&[0.0; 6], 2, 3, &[0.0; 6], 3),
                Err(MetalError::Shape {
                    operation: "matmul_f32",
                    ..
                })
            ));
            assert!(matches!(
                backend.softmax_f32(&[]),
                Err(MetalError::Shape {
                    operation: "softmax_f32",
                    ..
                })
            ));
            assert_eq!(
                backend.softmax_f32(&[0.0, f32::NAN]).unwrap_err(),
                MetalError::NonFiniteInput {
                    operation: "softmax_f32",
                    index: 1
                }
            );
            assert_eq!(
                backend.softmax_f32(&[f32::INFINITY]).unwrap_err(),
                MetalError::NonFiniteInput {
                    operation: "softmax_f32",
                    index: 0
                }
            );
            assert!(matches!(
                backend.vector_add_with_fallback(&[1.0], &[1.0, 2.0]),
                Err(MetalError::Shape {
                    operation: "vector_add",
                    ..
                })
            ));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_backend_open_selects_metal_and_runs_all_kernels() {
        let backend = MetalBackend::open();
        assert!(
            backend.unit().is_metal(),
            "expected Metal on this macOS host, got {:?}",
            backend.unit()
        );
        assert!(backend.metal_device().is_some());
        assert!(backend.fallback_reason().is_none());

        let a = seeded(11, 33);
        let b = seeded(12, 33);
        assert_close(
            &backend.vector_add(&a, &b).unwrap(),
            &cpu::vector_add(&a, &b),
            1e-6,
            0.0,
            "backend vector_add",
        );
        let matrix = seeded(13, 5 * 33);
        let vector = seeded(14, 33);
        assert_close(
            &backend.gemv_f32(&matrix, 5, 33, &vector).unwrap(),
            &cpu::gemv_f32(&matrix, 5, 33, &vector),
            1e-4,
            1e-4,
            "backend gemv",
        );
        let lhs = seeded(15, 5 * 33);
        let rhs = seeded(16, 33 * 4);
        assert_close(
            &backend.matmul_f32(&lhs, 5, 33, &rhs, 4).unwrap(),
            &cpu::matmul_f32(&lhs, 5, 33, &rhs, 4),
            1e-4,
            1e-4,
            "backend matmul",
        );
        let input = seeded(17, 65);
        assert_close(
            &backend.softmax_f32(&input).unwrap(),
            &cpu::softmax_f32(&input),
            1e-5,
            1e-4,
            "backend softmax",
        );

        let result = backend.vector_add_with_fallback(&a, &b).unwrap();
        assert_eq!(result.unit, ComputeUnit::Metal);
        assert_close(
            &result.value,
            &cpu::vector_add(&a, &b),
            1e-6,
            0.0,
            "backend vector_add_with_fallback",
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn metal_device_is_unavailable_off_macos_and_backend_falls_back() {
        assert!(matches!(
            MetalDevice::new(),
            Err(MetalError::Unavailable { .. })
        ));
        let backend = MetalBackend::open();
        assert!(matches!(backend.unit(), ComputeUnit::CpuFallback { .. }));
        assert!(backend.fallback_reason().is_some());
        let a = seeded(1, 17);
        let b = seeded(2, 17);
        assert_eq!(backend.vector_add(&a, &b).unwrap(), cpu::vector_add(&a, &b));
    }

    #[test]
    fn new_kernel_invalid_inputs_are_typed() {
        let backend = MetalBackend::cpu("new-kernel-errors");
        assert!(matches!(
            backend.block_dequantize_f32(&[1.0; 8], &[1.0], 0),
            Err(MetalError::Shape {
                operation: "block_dequantize_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.block_dequantize_f32(&[1.0; 8], &[1.0], 3),
            Err(MetalError::Shape {
                operation: "block_dequantize_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.block_dequantize_f32(&[1.0; 8], &[1.0], 4),
            Err(MetalError::Shape {
                operation: "block_dequantize_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.block_scaled_gemv_f32(&[0.0; 6], &[1.0; 2], 2, 3, 2, &[1.0; 3]),
            Err(MetalError::Shape {
                operation: "block_scaled_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.silu_mul_f32(&[], &[]),
            Err(MetalError::Shape {
                operation: "silu_mul_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.silu_mul_f32(&[1.0], &[1.0, 2.0]),
            Err(MetalError::Shape {
                operation: "silu_mul_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_f32(&[], &[], &[], 0, 1, 1, false, 1.0),
            Err(MetalError::Shape {
                operation: "attention_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_f32(&[0.0; 4], &[0.0; 4], &[0.0; 4], 2, 2, 2, false, f32::NAN),
            Err(MetalError::InvalidArgument {
                operation: "attention_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_f32(&[f32::NAN, 0.0], &[0.0; 2], &[0.0; 2], 1, 1, 2, false, 1.0),
            Err(MetalError::NonFiniteInput {
                operation: "attention_f32",
                index: 0
            })
        ));
    }

    #[test]
    fn new_kernel_cpu_fallback_matches_reference() {
        let backend = MetalBackend::cpu("new-kernel-test");
        let fallback_unit = || ComputeUnit::CpuFallback {
            reason: "new-kernel-test".to_string(),
        };

        let values = seeded(0x7001, 96);
        let scales: Vec<f32> = seeded(0x7002, 3)
            .into_iter()
            .map(|value| value * 0.5 + 0.25)
            .collect();
        let decoded = backend.block_dequantize_f32(&values, &scales, 32).unwrap();
        assert_eq!(decoded, cpu::block_dequantize_f32(&values, &scales, 32));
        let result = backend
            .block_dequantize_f32_with_fallback(&values, &scales, 32)
            .unwrap();
        assert_eq!(result.unit, fallback_unit());
        assert_eq!(result.value, decoded);

        let (rows, cols, block_size) = (5usize, 64usize, 16usize);
        let blocks_per_row = cols / block_size;
        let matrix = seeded(0x7003, rows * cols);
        let scales: Vec<f32> = seeded(0x7004, rows * blocks_per_row)
            .into_iter()
            .map(|value| value * 0.5 + 0.25)
            .collect();
        let vector = seeded(0x7005, cols);
        let expected =
            cpu::block_scaled_gemv_f32(&matrix, &scales, rows, cols, block_size, &vector);
        let got = backend
            .block_scaled_gemv_f32(&matrix, &scales, rows, cols, block_size, &vector)
            .unwrap();
        assert_eq!(got, expected);
        let result = backend
            .block_scaled_gemv_f32_with_fallback(&matrix, &scales, rows, cols, block_size, &vector)
            .unwrap();
        assert_eq!(result.unit, fallback_unit());
        assert_eq!(result.value, got);

        let gate = seeded(0x7006, 129);
        let up = seeded(0x7007, 129);
        let expected = cpu::silu_mul_f32(&gate, &up);
        assert_eq!(backend.silu_mul_f32(&gate, &up).unwrap(), expected);
        let result = backend.silu_mul_f32_with_fallback(&gate, &up).unwrap();
        assert_eq!(result.unit, fallback_unit());
        assert_eq!(result.value, expected);

        let (queries, keys, head_dim) = (3usize, 5usize, 8usize);
        let query = seeded(0x7008, queries * head_dim);
        let key = seeded(0x7009, keys * head_dim);
        let value = seeded(0x700a, keys * head_dim);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let expected =
            cpu::attention_f32(&query, &key, &value, queries, keys, head_dim, true, scale);
        assert_eq!(
            backend
                .attention_f32(&query, &key, &value, queries, keys, head_dim, true, scale)
                .unwrap(),
            expected
        );
        let result = backend
            .attention_f32_with_fallback(&query, &key, &value, queries, keys, head_dim, true, scale)
            .unwrap();
        assert_eq!(result.unit, fallback_unit());
        assert_eq!(result.value, expected);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_new_kernels_match_cpu() {
        let device = gpu();

        let mut worst_dequant = 0.0f32;
        for (case, (n, block)) in [(32usize, 32usize), (128, 32), (1024, 64), (37, 1)]
            .into_iter()
            .enumerate()
        {
            let values = seeded(0x7100 + case as u64, n);
            let blocks = n / block;
            let scales: Vec<f32> = seeded(0x7200 + case as u64, blocks)
                .into_iter()
                .map(|value| value * 0.5 + 0.25)
                .collect();
            let actual = device
                .block_dequantize_f32(&values, &scales, block)
                .expect("Metal block_dequantize_f32");
            let expected = cpu::block_dequantize_f32(&values, &scales, block);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-6,
                1e-6,
                &format!("block_dequantize n={n} block={block}"),
            );
            worst_dequant = worst_dequant.max(max_diff);
            println!("block_dequantize n={n} block={block}: max_abs_diff={max_diff:e}");
        }
        println!("block_dequantize worst max_abs_diff={worst_dequant:e} (atol=1e-6, rtol=1e-6)");

        let mut worst_block_gemv = 0.0f32;
        for (case, (rows, cols, block)) in [
            (1usize, 32usize, 32usize),
            (7, 128, 32),
            (64, 256, 64),
            (5, 33, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let blocks_per_row = cols / block;
            let matrix = seeded(0x7300 + case as u64, rows * cols);
            let scales: Vec<f32> = seeded(0x7400 + case as u64, rows * blocks_per_row)
                .into_iter()
                .map(|value| value * 0.5 + 0.25)
                .collect();
            let vector = seeded(0x7500 + case as u64, cols);
            let actual = device
                .block_scaled_gemv_f32(&matrix, &scales, rows, cols, block, &vector)
                .expect("Metal block_scaled_gemv_f32");
            let expected = cpu::block_scaled_gemv_f32(&matrix, &scales, rows, cols, block, &vector);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!("block_scaled_gemv rows={rows} cols={cols} block={block}"),
            );
            worst_block_gemv = worst_block_gemv.max(max_diff);
            println!(
                "block_scaled_gemv rows={rows} cols={cols} block={block}: max_abs_diff={max_diff:e}"
            );
        }
        println!(
            "block_scaled_gemv worst max_abs_diff={worst_block_gemv:e} (atol=1e-4, rtol=1e-4)"
        );

        let mut worst_silu = 0.0f32;
        for (case, len) in [1usize, 7, 257, 4096].into_iter().enumerate() {
            let gate: Vec<f32> = seeded(0x7600 + case as u64, len)
                .into_iter()
                .map(|value| value * 4.0)
                .collect();
            let up = seeded(0x7700 + case as u64, len);
            let actual = device.silu_mul_f32(&gate, &up).expect("Metal silu_mul_f32");
            let expected = cpu::silu_mul_f32(&gate, &up);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-5,
                1e-4,
                &format!("silu_mul len={len}"),
            );
            worst_silu = worst_silu.max(max_diff);
            println!("silu_mul len={len}: max_abs_diff={max_diff:e}");
        }
        println!("silu_mul worst max_abs_diff={worst_silu:e} (atol=1e-5, rtol=1e-4)");

        let mut worst_attention = 0.0f32;
        for (case, (queries, keys, head_dim, causal)) in [
            (1usize, 1usize, 1usize, false),
            (1, 1, 1, true),
            (3, 5, 8, false),
            (3, 5, 8, true),
            (17, 33, 64, true),
            (4, 9, 16, false),
        ]
        .into_iter()
        .enumerate()
        {
            let query = seeded(0x7800 + case as u64, queries * head_dim);
            let key = seeded(0x7900 + case as u64, keys * head_dim);
            let value = seeded(0x7a00 + case as u64, keys * head_dim);
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let actual = device
                .attention_f32(&query, &key, &value, queries, keys, head_dim, causal, scale)
                .expect("Metal attention_f32");
            let expected =
                cpu::attention_f32(&query, &key, &value, queries, keys, head_dim, causal, scale);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!(
                    "attention queries={queries} keys={keys} head_dim={head_dim} causal={causal}"
                ),
            );
            worst_attention = worst_attention.max(max_diff);
            println!(
                "attention queries={queries} keys={keys} head_dim={head_dim} causal={causal}: max_abs_diff={max_diff:e}"
            );
        }
        println!("attention worst max_abs_diff={worst_attention:e} (atol=1e-4, rtol=1e-4)");

        // Causal row 0 can only attend to key 0, so its output equals value[0].
        let (queries, keys, head_dim) = (4usize, 6usize, 8usize);
        let query = seeded(0x7b00, queries * head_dim);
        let key = seeded(0x7b01, keys * head_dim);
        let value = seeded(0x7b02, keys * head_dim);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let causal = device
            .attention_f32(&query, &key, &value, queries, keys, head_dim, true, scale)
            .unwrap();
        assert_close(
            &causal[..head_dim],
            &value[..head_dim],
            1e-5,
            1e-5,
            "causal row 0 == value[0]",
        );
    }

    #[test]
    fn native_kernel_invalid_inputs_are_typed() {
        let backend = MetalBackend::cpu("native-kernel-errors");
        assert!(matches!(
            backend.gemv_f16_block_scaled_f32(&[0u16; 4], &[1.0; 2], 2, 2, 3, &[0.0; 2]),
            Err(MetalError::Shape {
                operation: "gemv_f16_block_scaled_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.gemv_f16_block_scaled_f32(&[0u16; 4], &[1.0], 2, 2, 2, &[0.0; 2]),
            Err(MetalError::Shape {
                operation: "gemv_f16_block_scaled_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.gemv_bf16_block_scaled_f32(&[0u16; 8], &[1.0], 2, 4, 4, &[0.0; 4]),
            Err(MetalError::Shape {
                operation: "gemv_bf16_block_scaled_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q8_0_gemv_f32(&[0u8; 34], 1, 31, &[0.0; 31]),
            Err(MetalError::Shape {
                operation: "q8_0_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q8_0_gemv_f32(&[0u8; 33], 1, 32, &[0.0; 32]),
            Err(MetalError::Shape {
                operation: "q8_0_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_gqa_f32(&[0.0; 6], &[0.0; 8], &[0.0; 8], 1, 2, 3, 2, 2, false, 1.0),
            Err(MetalError::Shape {
                operation: "attention_gqa_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_gqa_f32(&[0.0; 12], &[0.0; 4], &[0.0; 4], 3, 2, 2, 1, 2, true, 1.0),
            Err(MetalError::Shape {
                operation: "attention_gqa_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_gqa_f32(
                &[0.0; 4],
                &[0.0; 2],
                &[0.0; 2],
                1,
                1,
                2,
                1,
                2,
                false,
                f32::NAN
            ),
            Err(MetalError::InvalidArgument {
                operation: "attention_gqa_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_gqa_f32(
                &[f32::NAN, 0.0, 0.0, 0.0],
                &[0.0; 2],
                &[0.0; 2],
                1,
                1,
                2,
                1,
                2,
                false,
                1.0
            ),
            Err(MetalError::NonFiniteInput {
                operation: "attention_gqa_f32",
                index: 0
            })
        ));
    }

    #[test]
    fn q8_0_cpu_reference_matches_tensors_codec() {
        use crate::tensors::{bf16_to_f32, dequantize_block, f16_to_f32, DType};

        let block = seeded_q8_0_blocks(0x8100, 1, 32);
        let vector = seeded(0x8101, 32);
        let mut decoded = [0.0f32; 32];
        dequantize_block(DType::Q8_0, &block, &mut decoded).unwrap();
        let dot = decoded
            .iter()
            .zip(&vector)
            .fold(0.0f32, |acc, (decoded, input)| acc + decoded * input);
        assert_eq!(cpu::q8_0_gemv_f32(&block, 1, 32, &vector), vec![dot]);

        for bits in [0x0000u16, 0x0001, 0x3c00, 0x8000, 0x7bff, 0x7c00, 0xfc00] {
            let got = cpu::gemv_f16_block_scaled_f32(&[bits], &[1.0], 1, 1, 1, &[1.0]);
            // The GEMV accumulates into a +0.0 accumulator with a 1.0 scale and
            // a 1.0 vector, so signed zero becomes +0.0; all other finite/inf
            // codec results must match exactly.
            let expected = 0.0f32 + (f16_to_f32(bits) * 1.0f32) * 1.0f32;
            assert_eq!(got[0].to_bits(), expected.to_bits(), "F16 bits {bits:#06x}");
        }
        for bits in [0x0000u16, 0x0001, 0x3f80, 0x8000, 0x7f7f, 0x7f80, 0xff80] {
            let got = cpu::gemv_bf16_block_scaled_f32(&[bits], &[1.0], 1, 1, 1, &[1.0]);
            let expected = 0.0f32 + (bf16_to_f32(bits) * 1.0f32) * 1.0f32;
            assert_eq!(
                got[0].to_bits(),
                expected.to_bits(),
                "BF16 bits {bits:#06x}"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn native_kernel_cpu_fallback_matches_reference() {
        let backend = MetalBackend::cpu("native-kernel-test");
        let fallback_unit = || ComputeUnit::CpuFallback {
            reason: "native-kernel-test".to_string(),
        };
        let (rows, cols, block_size) = (4usize, 64usize, 32usize);
        let blocks_per_row = cols / block_size;
        let f16_matrix = seeded_f16_bits(0x8001, rows * cols);
        let bf16_matrix = seeded_bf16_bits(0x8002, rows * cols);
        let scales: Vec<f32> = seeded(0x8003, rows * blocks_per_row)
            .into_iter()
            .map(|value| value * 0.5 + 0.25)
            .collect();
        let vector = seeded(0x8004, cols);

        let expected =
            cpu::gemv_f16_block_scaled_f32(&f16_matrix, &scales, rows, cols, block_size, &vector);
        assert_eq!(
            backend
                .gemv_f16_block_scaled_f32(&f16_matrix, &scales, rows, cols, block_size, &vector)
                .unwrap(),
            expected
        );
        let result = backend
            .gemv_f16_block_scaled_f32_with_fallback(
                &f16_matrix,
                &scales,
                rows,
                cols,
                block_size,
                &vector,
            )
            .unwrap();
        assert_eq!(result.unit, fallback_unit());
        assert_eq!(result.value, expected);

        let expected =
            cpu::gemv_bf16_block_scaled_f32(&bf16_matrix, &scales, rows, cols, block_size, &vector);
        assert_eq!(
            backend
                .gemv_bf16_block_scaled_f32(&bf16_matrix, &scales, rows, cols, block_size, &vector)
                .unwrap(),
            expected
        );
        let result = backend
            .gemv_bf16_block_scaled_f32_with_fallback(
                &bf16_matrix,
                &scales,
                rows,
                cols,
                block_size,
                &vector,
            )
            .unwrap();
        assert_eq!(result.unit, fallback_unit());
        assert_eq!(result.value, expected);

        let blocks = seeded_q8_0_blocks(0x8005, rows, cols);
        let expected = cpu::q8_0_gemv_f32(&blocks, rows, cols, &vector);
        assert_eq!(
            backend.q8_0_gemv_f32(&blocks, rows, cols, &vector).unwrap(),
            expected
        );
        let result = backend
            .q8_0_gemv_f32_with_fallback(&blocks, rows, cols, &vector)
            .unwrap();
        assert_eq!(result.unit, fallback_unit());
        assert_eq!(result.value, expected);

        let (queries, keys, num_heads, num_kv_heads, head_dim) =
            (2usize, 4usize, 4usize, 2usize, 8usize);
        let query = seeded(0x8006, queries * num_heads * head_dim);
        let key = seeded(0x8007, keys * num_kv_heads * head_dim);
        let value = seeded(0x8008, keys * num_kv_heads * head_dim);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let expected = cpu::attention_gqa_f32(
            &query,
            &key,
            &value,
            queries,
            keys,
            num_heads,
            num_kv_heads,
            head_dim,
            true,
            scale,
        );
        assert_eq!(
            backend
                .attention_gqa_f32(
                    &query,
                    &key,
                    &value,
                    queries,
                    keys,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    true,
                    scale,
                )
                .unwrap(),
            expected
        );
        let result = backend
            .attention_gqa_f32_with_fallback(
                &query,
                &key,
                &value,
                queries,
                keys,
                num_heads,
                num_kv_heads,
                head_dim,
                true,
                scale,
            )
            .unwrap();
        assert_eq!(result.unit, fallback_unit());
        assert_eq!(result.value, expected);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_native_kernels_match_cpu() {
        let device = gpu();

        let mut worst_f16 = 0.0f32;
        for (case, (rows, cols, block)) in [
            (1usize, 32usize, 32usize),
            (7, 128, 32),
            (64, 256, 64),
            (5, 33, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let matrix = seeded_f16_bits(0x8200 + case as u64, rows * cols);
            let scales: Vec<f32> = seeded(0x8300 + case as u64, rows * (cols / block))
                .into_iter()
                .map(|value| value * 0.5 + 0.25)
                .collect();
            let vector = seeded(0x8400 + case as u64, cols);
            let actual = device
                .gemv_f16_block_scaled_f32(&matrix, &scales, rows, cols, block, &vector)
                .expect("Metal gemv_f16_block_scaled_f32");
            let expected =
                cpu::gemv_f16_block_scaled_f32(&matrix, &scales, rows, cols, block, &vector);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!("f16_block_gemv rows={rows} cols={cols} block={block}"),
            );
            worst_f16 = worst_f16.max(max_diff);
            println!(
                "f16_block_gemv rows={rows} cols={cols} block={block}: max_abs_diff={max_diff:e}"
            );
        }
        println!("f16_block_gemv worst max_abs_diff={worst_f16:e} (atol=1e-4, rtol=1e-4)");

        let mut worst_bf16 = 0.0f32;
        for (case, (rows, cols, block)) in [
            (1usize, 32usize, 32usize),
            (7, 128, 32),
            (64, 256, 64),
            (5, 33, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let matrix = seeded_bf16_bits(0x8500 + case as u64, rows * cols);
            let scales: Vec<f32> = seeded(0x8600 + case as u64, rows * (cols / block))
                .into_iter()
                .map(|value| value * 0.5 + 0.25)
                .collect();
            let vector = seeded(0x8700 + case as u64, cols);
            let actual = device
                .gemv_bf16_block_scaled_f32(&matrix, &scales, rows, cols, block, &vector)
                .expect("Metal gemv_bf16_block_scaled_f32");
            let expected =
                cpu::gemv_bf16_block_scaled_f32(&matrix, &scales, rows, cols, block, &vector);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!("bf16_block_gemv rows={rows} cols={cols} block={block}"),
            );
            worst_bf16 = worst_bf16.max(max_diff);
            println!(
                "bf16_block_gemv rows={rows} cols={cols} block={block}: max_abs_diff={max_diff:e}"
            );
        }
        println!("bf16_block_gemv worst max_abs_diff={worst_bf16:e} (atol=1e-4, rtol=1e-4)");

        let mut worst_q8 = 0.0f32;
        for (case, (rows, cols)) in [(1usize, 32usize), (7, 64), (64, 256), (5, 96)]
            .into_iter()
            .enumerate()
        {
            let blocks = seeded_q8_0_blocks(0x8800 + case as u64, rows, cols);
            let vector = seeded(0x8900 + case as u64, cols);
            let actual = device
                .q8_0_gemv_f32(&blocks, rows, cols, &vector)
                .expect("Metal q8_0_gemv_f32");
            let expected = cpu::q8_0_gemv_f32(&blocks, rows, cols, &vector);
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!("q8_0_gemv rows={rows} cols={cols}"),
            );
            worst_q8 = worst_q8.max(max_diff);
            println!("q8_0_gemv rows={rows} cols={cols}: max_abs_diff={max_diff:e}");
        }
        println!("q8_0_gemv worst max_abs_diff={worst_q8:e} (atol=1e-4, rtol=1e-4)");

        let mut worst_gqa = 0.0f32;
        for (case, (queries, keys, num_heads, num_kv_heads, head_dim, causal)) in [
            (1usize, 1usize, 2usize, 2usize, 4usize, false),
            (1, 5, 4, 2, 8, true),
            (3, 6, 4, 2, 16, true),
            (2, 5, 6, 1, 8, false),
            (4, 4, 2, 1, 33, true),
            (5, 7, 4, 4, 16, false),
        ]
        .into_iter()
        .enumerate()
        {
            let query = seeded(0x8a00 + case as u64, queries * num_heads * head_dim);
            let key = seeded(0x8b00 + case as u64, keys * num_kv_heads * head_dim);
            let value = seeded(0x8c00 + case as u64, keys * num_kv_heads * head_dim);
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let actual = device
                .attention_gqa_f32(
                    &query,
                    &key,
                    &value,
                    queries,
                    keys,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    causal,
                    scale,
                )
                .expect("Metal attention_gqa_f32");
            let expected = cpu::attention_gqa_f32(
                &query,
                &key,
                &value,
                queries,
                keys,
                num_heads,
                num_kv_heads,
                head_dim,
                causal,
                scale,
            );
            let max_diff = assert_close(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!(
                    "gqa_attention q={queries} k={keys} heads={num_heads} kv_heads={num_kv_heads} d={head_dim} causal={causal}"
                ),
            );
            worst_gqa = worst_gqa.max(max_diff);
            println!(
                "gqa_attention q={queries} k={keys} heads={num_heads} kv_heads={num_kv_heads} d={head_dim} causal={causal}: max_abs_diff={max_diff:e}"
            );
        }
        println!("gqa_attention worst max_abs_diff={worst_gqa:e} (atol=1e-4, rtol=1e-4)");

        // Cache-friendly decode: q_len == 1 with causal=true attends the full
        // cached history and must equal the non-causal kernel result.
        let (keys, num_heads, num_kv_heads, head_dim) = (5usize, 4usize, 2usize, 8usize);
        let query = seeded(0x8d00, num_heads * head_dim);
        let key = seeded(0x8d01, keys * num_kv_heads * head_dim);
        let value = seeded(0x8d02, keys * num_kv_heads * head_dim);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let causal = device
            .attention_gqa_f32(
                &query,
                &key,
                &value,
                1,
                keys,
                num_heads,
                num_kv_heads,
                head_dim,
                true,
                scale,
            )
            .unwrap();
        let full = device
            .attention_gqa_f32(
                &query,
                &key,
                &value,
                1,
                keys,
                num_heads,
                num_kv_heads,
                head_dim,
                false,
                scale,
            )
            .unwrap();
        assert_eq!(
            causal, full,
            "q_len=1 causal decode must match full attention"
        );
    }

    #[test]
    fn ggml_quantized_cpu_fallback_matches_tensors_codec() {
        let backend = MetalBackend::cpu("ggml-test");
        let formats = [
            (GgmlGemvFormat::Q4_0, 4usize, 64usize),
            (GgmlGemvFormat::Q4_1, 4, 64),
            (GgmlGemvFormat::Q4_K, 2, 256),
            (GgmlGemvFormat::Q6_K, 2, 256),
        ];
        for (index, (format, rows, cols)) in formats.into_iter().enumerate() {
            let blocks = seeded_ggml_blocks(0x9000 + index as u64, format, rows, cols);
            let vector = seeded(0x9100 + index as u64, cols);
            let expected = reference_ggml_gemv(format, &blocks, rows, cols, &vector);
            let cpu_value = cpu::ggml_gemv_f32(format.dtype(), &blocks, rows, cols, &vector);
            assert_close(
                &cpu_value,
                &expected,
                1e-5,
                1e-5,
                &format!("cpu ggml {}", format.name()),
            );
            let actual = backend_ggml_gemv(&backend, format, &blocks, rows, cols, &vector).unwrap();
            assert_close(
                &actual,
                &expected,
                1e-5,
                1e-5,
                &format!("fallback ggml {}", format.name()),
            );
            let result =
                backend_ggml_gemv_with_fallback(&backend, format, &blocks, rows, cols, &vector)
                    .unwrap();
            assert_eq!(
                result.unit,
                ComputeUnit::CpuFallback {
                    reason: "ggml-test".to_string()
                }
            );
            assert_close(
                &result.value,
                &expected,
                1e-5,
                1e-5,
                &format!("with_fallback ggml {}", format.name()),
            );
        }
    }

    #[test]
    fn ggml_quantized_invalid_inputs_are_typed() {
        let backend = MetalBackend::cpu("ggml-errors");
        assert!(matches!(
            backend.q4_0_gemv_f32(&[0u8; 18], 1, 31, &[0.0; 31]),
            Err(MetalError::Shape {
                operation: "q4_0_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q4_0_gemv_f32(&[0u8; 17], 1, 32, &[0.0; 32]),
            Err(MetalError::Shape {
                operation: "q4_0_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q4_1_gemv_f32(&[0u8; 19], 1, 32, &[0.0; 32]),
            Err(MetalError::Shape {
                operation: "q4_1_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q4_1_gemv_f32(&[0u8; 20], 1, 32, &[0.0; 31]),
            Err(MetalError::Shape {
                operation: "q4_1_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q4_k_gemv_f32(&[0u8; 144], 1, 255, &[0.0; 255]),
            Err(MetalError::Shape {
                operation: "q4_k_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q4_k_gemv_f32(&[0u8; 143], 1, 256, &[0.0; 256]),
            Err(MetalError::Shape {
                operation: "q4_k_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q6_k_gemv_f32(&[0u8; 210], 1, 256, &[0.0; 255]),
            Err(MetalError::Shape {
                operation: "q6_k_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q6_k_gemv_f32(&[0u8; 209], 1, 256, &[0.0; 256]),
            Err(MetalError::Shape {
                operation: "q6_k_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q4_0_gemv_f32(&[], 0, 32, &[0.0; 32]),
            Err(MetalError::Shape {
                operation: "q4_0_gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.q6_k_gemv_f32_with_fallback(&[0u8; 209], 1, 256, &[0.0; 256]),
            Err(MetalError::Shape {
                operation: "q6_k_gemv_f32",
                ..
            })
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_ggml_quantized_gemv_matches_cpu() {
        let device = gpu();
        let cases = [
            (
                GgmlGemvFormat::Q4_0,
                vec![(1usize, 32usize), (7, 64), (33, 256), (5, 96)],
            ),
            (
                GgmlGemvFormat::Q4_1,
                vec![(1, 32), (7, 64), (33, 256), (5, 96)],
            ),
            (
                GgmlGemvFormat::Q4_K,
                vec![(1, 256), (4, 512), (16, 256), (3, 768)],
            ),
            (
                GgmlGemvFormat::Q6_K,
                vec![(1, 256), (4, 512), (16, 256), (3, 768)],
            ),
        ];
        for (format_index, (format, shapes)) in cases.into_iter().enumerate() {
            let mut worst = 0.0f32;
            for (case_index, (rows, cols)) in shapes.into_iter().enumerate() {
                let seed = 0x9200 + format_index as u64 * 0x100 + case_index as u64;
                let blocks = seeded_ggml_blocks(seed, format, rows, cols);
                let vector = seeded(seed + 0x80, cols);
                let actual = device_ggml_gemv(&device, format, &blocks, rows, cols, &vector)
                    .expect("Metal GGML GEMV");
                let expected = reference_ggml_gemv(format, &blocks, rows, cols, &vector);
                let max_diff = assert_close(
                    &actual,
                    &expected,
                    1e-4,
                    1e-4,
                    &format!("ggml {} rows={rows} cols={cols}", format.name()),
                );
                worst = worst.max(max_diff);
                println!(
                    "ggml_{} rows={rows} cols={cols}: max_abs_diff={max_diff:e}",
                    format.name()
                );
            }
            println!(
                "ggml_{} worst max_abs_diff={worst:e} (atol=1e-4, rtol=1e-4)",
                format.name()
            );
        }
    }

    #[test]
    fn ggml_dispatch_helper_respects_threshold_and_metadata() {
        reset_forward_metal_state();
        let blocks = seeded_ggml_blocks(0x9300, GgmlGemvFormat::Q4_0, 1, 32);
        let vector = seeded(0x9301, 32);
        let skipped =
            metal_forward_ggml_gemv(GgmlGemvFormat::Q4_0, &blocks, 1, 32, &vector, 1_000_000);
        assert!(skipped.is_none());
        let stats = forward_metal_stats();
        assert_eq!(stats.metal, 0);
        assert_eq!(stats.cpu_small, 1);
        assert_eq!(
            GgmlGemvFormat::from_dtype(DType::Q4_0),
            Some(GgmlGemvFormat::Q4_0)
        );
        assert_eq!(GgmlGemvFormat::from_dtype(DType::Q8_0), None);
        assert_eq!(
            GgmlGemvFormat::Q6_K.block_bytes(),
            DType::Q6_K.block_bytes()
        );
        assert_eq!(
            GgmlGemvFormat::Q6_K.block_elements(),
            DType::Q6_K.block_elements()
        );
        assert_eq!(
            GgmlGemvFormat::Q4_K.block_bytes(),
            DType::Q4_K.block_bytes()
        );
        assert_eq!(
            GgmlGemvFormat::Q4_1.block_elements(),
            DType::Q4_1.block_elements()
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ggml_dispatch_helper_uses_metal_when_enabled() {
        reset_forward_metal_state();
        set_metal_acceleration(MetalAcceleration::Auto);
        assert_eq!(
            metal_acceleration(),
            MetalAcceleration::Auto,
            "unset BITINF_METAL for this Metal evidence test"
        );
        let cases = [
            (GgmlGemvFormat::Q4_0, 4usize, 64usize),
            (GgmlGemvFormat::Q4_1, 4, 64),
            (GgmlGemvFormat::Q4_K, 2, 256),
            (GgmlGemvFormat::Q6_K, 2, 256),
        ];
        for (index, (format, rows, cols)) in cases.into_iter().enumerate() {
            let blocks = seeded_ggml_blocks(0x9400 + index as u64, format, rows, cols);
            let vector = seeded(0x9500 + index as u64, cols);
            let expected = reference_ggml_gemv(format, &blocks, rows, cols, &vector);
            let actual = metal_forward_ggml_gemv(format, &blocks, rows, cols, &vector, 0)
                .expect("Metal dispatch should run");
            assert_close(
                &actual,
                &expected,
                1e-4,
                1e-4,
                &format!("dispatch ggml {}", format.name()),
            );
        }
        let stats = forward_metal_stats();
        assert_eq!(
            stats.metal,
            4,
            "stats: {stats:?}; last error: {:?}",
            last_forward_metal_error()
        );
        assert_eq!(stats.cpu_fallback, 0);
        println!("ggml dispatch stats={stats:?}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "timing benchmark; run with --ignored --nocapture"]
    fn benchmark_cpu_vs_metal_representative_shapes() {
        use std::time::{Duration, Instant};

        fn measure(mut f: impl FnMut()) -> Duration {
            let start = Instant::now();
            f();
            start.elapsed()
        }

        fn report(label: &str, cpu: Duration, metal: Duration, iters: usize) {
            let cpu_ms = cpu.as_secs_f64() * 1000.0 / iters as f64;
            let metal_ms = metal.as_secs_f64() * 1000.0 / iters as f64;
            let ratio = cpu_ms / metal_ms;
            let profile = if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            };
            println!(
                "bench {label}: cpu_avg_ms={cpu_ms:.3} metal_avg_ms={metal_ms:.3} cpu_over_metal={ratio:.2}x (iters={iters}, profile={profile})"
            );
        }

        let device = gpu();
        let iterations = 3usize;

        let (rows, cols) = (2048usize, 2048usize);
        let matrix = seeded(0xb001, rows * cols);
        let vector = seeded(0xb002, cols);
        let cpu_expected = cpu::gemv_f32(&matrix, rows, cols, &vector);
        let metal_expected = device.gemv_f32(&matrix, rows, cols, &vector).unwrap();
        assert_close(&metal_expected, &cpu_expected, 1e-4, 1e-4, "benchmark gemv");
        let cpu_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(cpu::gemv_f32(&matrix, rows, cols, &vector));
            }
        });
        let metal_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(device.gemv_f32(&matrix, rows, cols, &vector).unwrap());
            }
        });
        report(
            &format!("gemv_f32 {rows}x{cols} (float4 kernel)"),
            cpu_time,
            metal_time,
            iterations,
        );

        let (m, k, n) = (256usize, 256usize, 256usize);
        let lhs = seeded(0xb003, m * k);
        let rhs = seeded(0xb004, k * n);
        let cpu_expected = cpu::matmul_f32(&lhs, m, k, &rhs, n);
        let metal_expected = device.matmul_f32(&lhs, m, k, &rhs, n).unwrap();
        assert_close(
            &metal_expected,
            &cpu_expected,
            1e-4,
            1e-4,
            "benchmark matmul",
        );
        let cpu_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(cpu::matmul_f32(&lhs, m, k, &rhs, n));
            }
        });
        let metal_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(device.matmul_f32(&lhs, m, k, &rhs, n).unwrap());
            }
        });
        report(
            &format!("matmul_f32 {m}x{k}x{n} (16x16 tiled kernel)"),
            cpu_time,
            metal_time,
            iterations,
        );

        let len = 32768usize;
        let input: Vec<f32> = seeded(0xb005, len)
            .into_iter()
            .map(|value| value * 6.0)
            .collect();
        assert_close(
            &device.softmax_f32(&input).unwrap(),
            &cpu::softmax_f32(&input),
            1e-5,
            1e-4,
            "benchmark softmax",
        );
        let cpu_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(cpu::softmax_f32(&input));
            }
        });
        let metal_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(device.softmax_f32(&input).unwrap());
            }
        });
        report(
            &format!("softmax_f32 len={len} (one-thread kernel)"),
            cpu_time,
            metal_time,
            iterations,
        );

        let len = 1_048_576usize;
        let gate: Vec<f32> = seeded(0xb006, len)
            .into_iter()
            .map(|value| value * 4.0)
            .collect();
        let up = seeded(0xb007, len);
        assert_close(
            &device.silu_mul_f32(&gate, &up).unwrap(),
            &cpu::silu_mul_f32(&gate, &up),
            1e-5,
            1e-4,
            "benchmark silu_mul",
        );
        let cpu_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(cpu::silu_mul_f32(&gate, &up));
            }
        });
        let metal_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(device.silu_mul_f32(&gate, &up).unwrap());
            }
        });
        report(
            &format!("silu_mul_f32 len={len}"),
            cpu_time,
            metal_time,
            iterations,
        );

        let (queries, keys, head_dim) = (128usize, 128usize, 64usize);
        let query = seeded(0xb008, queries * head_dim);
        let key = seeded(0xb009, keys * head_dim);
        let value = seeded(0xb00a, keys * head_dim);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        assert_close(
            &device
                .attention_f32(&query, &key, &value, queries, keys, head_dim, true, scale)
                .unwrap(),
            &cpu::attention_f32(&query, &key, &value, queries, keys, head_dim, true, scale),
            1e-4,
            1e-4,
            "benchmark attention",
        );
        let cpu_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(cpu::attention_f32(
                    &query, &key, &value, queries, keys, head_dim, true, scale,
                ));
            }
        });
        let metal_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(
                    device
                        .attention_f32(&query, &key, &value, queries, keys, head_dim, true, scale)
                        .unwrap(),
                );
            }
        });
        report(
            &format!("attention_f32 q={queries} k={keys} d={head_dim} causal"),
            cpu_time,
            metal_time,
            iterations,
        );

        let (block_rows, block_cols, block_size) = (2048usize, 2048usize, 32usize);
        let block_scales: Vec<f32> = seeded(0xb00b, block_rows * (block_cols / block_size))
            .into_iter()
            .map(|value| value * 0.5 + 0.25)
            .collect();
        let block_vector = seeded(0xb00c, block_cols);
        let f16_matrix = seeded_f16_bits(0xb00d, block_rows * block_cols);
        assert_close(
            &device
                .gemv_f16_block_scaled_f32(
                    &f16_matrix,
                    &block_scales,
                    block_rows,
                    block_cols,
                    block_size,
                    &block_vector,
                )
                .unwrap(),
            &cpu::gemv_f16_block_scaled_f32(
                &f16_matrix,
                &block_scales,
                block_rows,
                block_cols,
                block_size,
                &block_vector,
            ),
            1e-4,
            1e-4,
            "benchmark f16 block gemv",
        );
        let cpu_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(cpu::gemv_f16_block_scaled_f32(
                    &f16_matrix,
                    &block_scales,
                    block_rows,
                    block_cols,
                    block_size,
                    &block_vector,
                ));
            }
        });
        let metal_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(
                    device
                        .gemv_f16_block_scaled_f32(
                            &f16_matrix,
                            &block_scales,
                            block_rows,
                            block_cols,
                            block_size,
                            &block_vector,
                        )
                        .unwrap(),
                );
            }
        });
        report(
            &format!("gemv_f16_block_scaled {block_rows}x{block_cols} block={block_size}"),
            cpu_time,
            metal_time,
            iterations,
        );

        let bf16_matrix = seeded_bf16_bits(0xb00e, block_rows * block_cols);
        assert_close(
            &device
                .gemv_bf16_block_scaled_f32(
                    &bf16_matrix,
                    &block_scales,
                    block_rows,
                    block_cols,
                    block_size,
                    &block_vector,
                )
                .unwrap(),
            &cpu::gemv_bf16_block_scaled_f32(
                &bf16_matrix,
                &block_scales,
                block_rows,
                block_cols,
                block_size,
                &block_vector,
            ),
            1e-4,
            1e-4,
            "benchmark bf16 block gemv",
        );
        let cpu_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(cpu::gemv_bf16_block_scaled_f32(
                    &bf16_matrix,
                    &block_scales,
                    block_rows,
                    block_cols,
                    block_size,
                    &block_vector,
                ));
            }
        });
        let metal_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(
                    device
                        .gemv_bf16_block_scaled_f32(
                            &bf16_matrix,
                            &block_scales,
                            block_rows,
                            block_cols,
                            block_size,
                            &block_vector,
                        )
                        .unwrap(),
                );
            }
        });
        report(
            &format!("gemv_bf16_block_scaled {block_rows}x{block_cols} block={block_size}"),
            cpu_time,
            metal_time,
            iterations,
        );

        let q8_blocks = seeded_q8_0_blocks(0xb00f, block_rows, block_cols);
        assert_close(
            &device
                .q8_0_gemv_f32(&q8_blocks, block_rows, block_cols, &block_vector)
                .unwrap(),
            &cpu::q8_0_gemv_f32(&q8_blocks, block_rows, block_cols, &block_vector),
            1e-4,
            1e-4,
            "benchmark q8_0 gemv",
        );
        let cpu_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(cpu::q8_0_gemv_f32(
                    &q8_blocks,
                    block_rows,
                    block_cols,
                    &block_vector,
                ));
            }
        });
        let metal_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(
                    device
                        .q8_0_gemv_f32(&q8_blocks, block_rows, block_cols, &block_vector)
                        .unwrap(),
                );
            }
        });
        report(
            &format!("q8_0_gemv_f32 {block_rows}x{block_cols}"),
            cpu_time,
            metal_time,
            iterations,
        );

        let (gqa_queries, gqa_keys, num_heads, num_kv_heads, head_dim) =
            (1usize, 2048usize, 8usize, 2usize, 64usize);
        let gqa_query = seeded(0xb010, gqa_queries * num_heads * head_dim);
        let gqa_key = seeded(0xb011, gqa_keys * num_kv_heads * head_dim);
        let gqa_value = seeded(0xb012, gqa_keys * num_kv_heads * head_dim);
        let gqa_scale = 1.0f32 / (head_dim as f32).sqrt();
        assert_close(
            &device
                .attention_gqa_f32(
                    &gqa_query,
                    &gqa_key,
                    &gqa_value,
                    gqa_queries,
                    gqa_keys,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    true,
                    gqa_scale,
                )
                .unwrap(),
            &cpu::attention_gqa_f32(
                &gqa_query,
                &gqa_key,
                &gqa_value,
                gqa_queries,
                gqa_keys,
                num_heads,
                num_kv_heads,
                head_dim,
                true,
                gqa_scale,
            ),
            1e-4,
            1e-4,
            "benchmark gqa decode",
        );
        let cpu_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(cpu::attention_gqa_f32(
                    &gqa_query,
                    &gqa_key,
                    &gqa_value,
                    gqa_queries,
                    gqa_keys,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    true,
                    gqa_scale,
                ));
            }
        });
        let metal_time = measure(|| {
            for _ in 0..iterations {
                std::hint::black_box(
                    device
                        .attention_gqa_f32(
                            &gqa_query,
                            &gqa_key,
                            &gqa_value,
                            gqa_queries,
                            gqa_keys,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            true,
                            gqa_scale,
                        )
                        .unwrap(),
                );
            }
        });
        report(
            &format!(
                "attention_gqa_f32 decode q={gqa_queries} k={gqa_keys} heads={num_heads} kv_heads={num_kv_heads} d={head_dim} causal"
            ),
            cpu_time,
            metal_time,
            iterations,
        );
    }
}
