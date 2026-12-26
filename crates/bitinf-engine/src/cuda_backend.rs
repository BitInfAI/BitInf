//! CUDA backend groundwork for the BitInf engine.
//!
//! This module adds the CUDA side of the accelerator boundary without
//! pretending a GPU path works on hosts that have no CUDA toolchain:
//!
//! * `cuda/kernels.cu` contains kernel source for F32 GEMV, tiled matmul,
//!   softmax, single-head scaled dot-product attention (scores+softmax and
//!   weighted sum), and RMSNorm, plus host-side C ABI launchers that load a
//!   PTX/cubin module via the CUDA Driver API, allocate/copy device buffers, and
//!   launch each kernel. The source is embedded with [`include_str!`] and is
//!   exposed as [`CUDA_KERNEL_SOURCE`].
//! * [`probe_cuda`] reports compile-time feature state ([`CUDA_FEATURE_ENABLED`],
//!   driven by the optional Cargo feature `cuda`), the runtime policy
//!   (`BITINF_CUDA=off|0|false|cpu|disabled` disables), tool/driver probes
//!   (`nvcc --version` and `nvidia-smi`), and dynamic-loader prerequisites
//!   (`libcuda`, launcher library, PTX/cubin module paths). Tool probes are
//!   process based; the launch binding is loaded dynamically via `dlopen`
//!   ([`CUDA_DRIVER_BINDING_LINKED`] is `true`).
//! * [`CudaBackend::open`] uses [`open_cuda_device`], which dynamically opens
//!   `libcuda`, a compiled launcher shared library, and a PTX/cubin module
//!   image via `dlopen`; when they are absent it records the typed reason and
//!   runs the scalar CPU fallback for GEMV, matmul, softmax, attention, and
//!   RMSNorm. [`open_cuda_device`] exposes the typed
//!   [`CudaError::Unavailable`] error directly for callers that need it.
//!   Optional environment overrides: `BITINF_CUDA_LIB` (driver library),
//!   `BITINF_CUDA_LAUNCHER` (compiled launcher `.so`/`.dylib`), and
//!   `BITINF_CUDA_MODULE` (PTX/cubin image). Defaults search standard driver
//!   names and `libbitinf_cuda_launch.*` / `kernels.ptx`/`kernels.cubin`
//!   candidates relative to the working directory and crate source tree.
//!   `scripts/build-gpu-launchers.sh` builds `libbitinf_cuda_launch.so`,
//!   `kernels.ptx`, and `kernels.cubin` with real nvcc when a CUDA toolkit is
//!   installed; it also supports `--dry-run`.
//!
//! # Status: kernel source statically checked; GPU paths untested
//!
//! The development host for this slice is macOS arm64 (Apple Silicon) with no
//! `nvcc`, no CUDA toolkit, and no NVIDIA driver. `cuda/kernels.cu` (device
//! kernels plus host C ABI launcher wrappers) is statically compile-checked
//! with clang 19 in CUDA host/device mode using minimal stub runtime headers
//! (`scripts/check-gpu-kernels.sh`); no real nvcc/hipcc build, driver launch,
//! or GPU execution has run, and on this host the Rust device methods return
//! [`CudaError::Unavailable`] rather than launching kernels. Tests cover probe
//! consistency, configuration parsing, kernel/launcher source presence, typed
//! input validation, CPU-fallback numerics, and the dynamic loader unavailable
//! path.
//!
//! # Reference note
//!
//! The available baseline checkout did not contain gemv/matmul/softmax/attention/
//! rmsnorm CUDA/HIP kernel files (only unrelated tool kernels); the embedded
//! sources are standalone implementations matching this module's CPU scalar
//! definitions and the kernel conventions documented in the source file.
//!
//! # Shapes
//!
//! All operations take dense row-major contiguous F32 slices with explicit
//! dimensions. Empty inputs, zero dimensions, dimension mismatches, overflow,
//! dimensions beyond `i32::MAX`, non-finite softmax/attention/RMSNorm inputs,
//! and invalid scales/epsilons are rejected with typed [`CudaError`] values.
#![allow(unexpected_cfgs)]

#[cfg(unix)]
use std::ffi::{c_char, c_int, c_void, CStr, CString};
#[cfg(windows)]
use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::{Mutex, OnceLock};

/// Embedded CUDA kernel source (`crates/bitinf-engine/cuda/kernels.cu`).
pub const CUDA_KERNEL_SOURCE: &str = include_str!("../cuda/kernels.cu");

/// Compile-time feature state. The current manifest does not declare a `cuda`
/// feature, so this is `false` unless the crate is built with that feature
/// added.
pub const CUDA_FEATURE_ENABLED: bool = cfg!(feature = "cuda");

/// Whether the dynamic CUDA driver/module launch loader is compiled in.
///
/// The loader resolves `libcuda` and a compiled launcher library with
/// `dlopen`/`dlsym` at runtime; it still returns [`CudaError::Unavailable`]
/// when no driver/module/GPU is present (as on the macOS development host).
pub const CUDA_DRIVER_BINDING_LINKED: bool = true;

/// Kernel entry points provided by [`CUDA_KERNEL_SOURCE`].
pub const CUDA_KERNEL_NAMES: &[&str] = &[
    "bi_gemv_f32",
    "bi_gemv_f32_dual",
    "bi_gemv_f32_quad",
    "bi_gemv_f32_multi",
    "bi_matmul_f32",
    "bi_gemv_quant_raw",
    "bi_expert_gate_up_batch",
    "bi_expert_down_batch",
    "bi_expert_gate_up_grouped",
    "bi_expert_down_grouped",
    "bi_softmax_f32",
    "bi_attention_scores_softmax_f32",
    "bi_attention_weighted_sum_f32",
    "bi_rmsnorm_f32",
    "bi_gdn_update",
    "bi_gdn_conv_l2norm",
    "bi_gdn_update_gated_norm",
    "bi_hc_read_norm",
    "bi_hc_read_down",
    "bi_hc_read_up",
    "bi_moe_shared_act",
    "bi_moe_combine",
    "bi_moe_topk_device",
    "bi_moe_combine_device",
    "bi_expert_gate_up_batch_indexed",
    "bi_expert_down_batch_indexed",
    "bi_attn_prepare_decode",
    "bi_attn_decode_f32",
];

/// C ABI symbols exported by the compiled CUDA launcher library and resolved
/// with `dlsym` by the dynamic loader.
pub const CUDA_LAUNCHER_SYMBOLS: &[&str] = &[
    "bi_cuda_load_module",
    "bi_cuda_unload_module",
    "bi_cuda_gemv_f32",
    "bi_cuda_matmul_f32",
    "bi_cuda_gemv_quant_raw",
    "bi_cuda_raw_upload",
    "bi_cuda_raw_free",
    "bi_cuda_gemv_quant_raw_device",
    "bi_cuda_expert_fused_batch",
    "bi_cuda_expert_grouped_batch",
    "bi_cuda_gemv_f32_device",
    "bi_cuda_softmax_f32",
    "bi_cuda_attention_f32",
    "bi_cuda_rms_norm_f32",
    "bi_cuda_gdn_update",
    "bi_cuda_gdn_update_device",
    "bi_cuda_gdn_state_download",
    "bi_cuda_gemv_f32_dual_device",
    "bi_cuda_gemv_f32_quad_device",
    "bi_cuda_gemv_f32_multi_device",
    "bi_cuda_gemv_f32_quad_device_out",
    "bi_cuda_gemv_f32_device_input",
    "bi_cuda_gdn_step_device",
    "bi_cuda_device_download",
    "bi_cuda_device_upload",
    "bi_cuda_hc_read_f32",
    "bi_cuda_moe_route_device",
    "bi_cuda_moe_step_device",
    "bi_cuda_moe_topk_device",
    "bi_cuda_moe_step_device_indirect",
    "bi_cuda_attn_decode_step",
    "bi_cuda_device_copy",
];

/// Maximum number of routed experts one device-chain MoE step can combine.
/// Mirrors `BI_MOE_MAX_TOP_K` in `cuda/kernels.cu` (the kernel parameter
/// buffer carries one f32 weight per selected expert).
pub const MOE_DEVICE_MAX_TOP_K: usize = 64;

/// Quantized expert matrix geometry for the device-chain MoE step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeExpertGeometry {
    /// GGML type id of the matrix blocks.
    pub dtype: i32,
    /// Bytes per quantized block.
    pub block_bytes: usize,
    /// Elements per quantized block.
    pub block_elements: usize,
}

/// Largest router-row count the device top-k kernel supports (dynamic shared
/// memory budget in `cuda/kernels.cu`, `BI_MOE_MAX_ROUTER_EXPERTS`).
pub const MOE_INDIRECT_MAX_ROUTER_EXPERTS: usize = 8192;

/// Device buffers used by the indirect (device top-k) MoE step in addition to
/// [`MoeStepBuffers`]. `handle_table_handle` holds the per-layer handle table
/// `gate[n] | up[n] | down[n]` of `u64` handles, maintained by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeIndirectBuffers {
    /// `[top_k]` i32 selected expert ids written by the device top-k kernel.
    pub ids_handle: u64,
    /// `[top_k]` f32 final route weights written by the device top-k kernel.
    pub weights_handle: u64,
    /// One u32 status word: 0 ok, 1 selected expert has no resident handle,
    /// 2 non-finite router logits.
    pub status_handle: u64,
    /// `[3 * router_rows]` u64 per-layer expert handle table.
    pub handle_table_handle: u64,
}

/// Device buffers used by the chained routed/shared MoE step. All of them are
/// fully overwritten by the step before they are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeStepBuffers {
    /// `[top_k, intermediate]` f32 routed gate/up activations.
    pub intermediate_handle: u64,
    /// `[top_k, hidden]` f32 routed expert outputs in rank order.
    pub expert_out_handle: u64,
    /// `[intermediate]` f32 shared-expert activation.
    pub shared_act_handle: u64,
    /// `[hidden]` f32 shared-expert down output.
    pub shared_out_handle: u64,
    /// `[hidden]` f32 combined MoE output.
    pub combined_handle: u64,
}

/// Device handles of one fused attention decode step. All handles are
/// caller-owned device buffers; `proj` holds the concatenated q/k/v projection
/// output (`q_rows = 2 * num_heads * head_dim`, then `num_kv_heads * head_dim`
/// k rows and the same number of v rows), `query`/`attended` hold
/// `[num_heads, head_dim]` f32, `scores` holds `[num_heads, kv_capacity]` f32,
/// `status` holds `[num_heads]` i32 softmax status words, `cache_k`/`cache_v`
/// hold `[kv_capacity, num_kv_heads * head_dim]` f32, and `inv_freq` holds
/// `base^(-2 * pair / rotary_dim)` for `pair < rotary_dim / 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnDecodeHandles {
    pub q_proj: u64,
    pub k_proj: u64,
    pub v_proj: u64,
    pub o_proj: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub inv_freq: u64,
    pub cache_k: u64,
    pub cache_v: u64,
    pub proj: u64,
    pub query: u64,
    pub attended: u64,
    pub scores: u64,
    pub status: u64,
}

/// Geometry and scalar parameters of one fused attention decode step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnDecodeGeometry {
    pub hidden: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    /// Cache slot written by this step (also the query position for RoPE when
    /// no M-RoPE sections are given); the attended history is `0..=position`.
    pub position: usize,
    /// Number of token slots in the device KV cache and score buffers.
    pub kv_capacity: usize,
    pub rms_eps: f32,
    pub scale: f32,
    /// Apply section-wise 3D M-RoPE (`mrope_sections` must have 3 sections
    /// summing to `rotary_dim / 2`).
    pub mrope: bool,
    /// Round K/V to FP16 precision (round-to-nearest-even) before the append.
    pub fp16_kv: bool,
}

/// One fused attention decode step: `[q|k|v]` quad GEMV -> QK RMSNorm +
/// RoPE/M-RoPE + optional fp16 KV rounding + KV append -> GQA decode attention
/// with sigmoid query gate -> o_proj GEMV. The call synchronizes once; `out`,
/// `kv_slot_out` (`[k slot | v slot]`) and `status_out` (all zero on success)
/// receive the host copies.
pub struct AttnDecodeStep<'a> {
    pub input: &'a [f32],
    pub handles: AttnDecodeHandles,
    pub geometry: AttnDecodeGeometry,
    /// M-RoPE sections (at least 3, first three used); ignored when
    /// `geometry.mrope` is false.
    pub mrope_sections: &'a [usize],
    /// `[temporal, height, width]` M-RoPE positions for this token.
    pub mrope_positions: [usize; 3],
    pub out: &'a mut [f32],
    pub kv_slot_out: &'a mut [f32],
    pub status_out: &'a mut [i32],
}

/// Typed failure of CUDA probing, validation, or device execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    /// No executable CUDA path exists (no feature, toolchain, driver, or
    /// runtime binding); `detail` explains which condition applied.
    Unavailable { detail: String },
    /// Shape/empty/overflow/`i32` limit validation failed.
    Shape {
        operation: &'static str,
        detail: String,
    },
    /// A scalar parameter or input value is not usable (for example a
    /// non-finite softmax/attention value, a non-positive scale, or an
    /// invalid epsilon).
    InvalidArgument {
        operation: &'static str,
        detail: String,
    },
}

impl CudaError {
    fn shape(operation: &'static str, detail: impl Into<String>) -> Self {
        Self::Shape {
            operation,
            detail: detail.into(),
        }
    }

    fn invalid(operation: &'static str, detail: impl Into<String>) -> Self {
        Self::InvalidArgument {
            operation,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable { detail } => write!(f, "CUDA backend unavailable: {detail}"),
            Self::Shape { operation, detail } => {
                write!(
                    f,
                    "CUDA operation `{operation}` rejected its input shape: {detail}"
                )
            }
            Self::InvalidArgument { operation, detail } => {
                write!(f, "CUDA operation `{operation}` rejected a value: {detail}")
            }
        }
    }
}

impl std::error::Error for CudaError {}

/// Runtime toggle for CUDA selection, read from `BITINF_CUDA`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceleratorPolicy {
    /// Probe and use CUDA when an executable path exists; otherwise CPU.
    Auto,
    /// Keep all operations on the CPU scalar fallback.
    Disabled,
}

impl AcceleratorPolicy {
    /// Parse `BITINF_CUDA`: `off`, `0`, `false`, `cpu`, `disable`, or
    /// `disabled` (case-insensitive, trimmed) disable CUDA; every other value
    /// or an unset variable selects [`AcceleratorPolicy::Auto`].
    pub fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("off" | "0" | "false" | "cpu" | "disable" | "disabled") => Self::Disabled,
            _ => Self::Auto,
        }
    }

    /// Stable lowercase identifier for diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Disabled => "disabled",
        }
    }
}

/// Effective CUDA policy for the calling process.
pub fn cuda_policy() -> AcceleratorPolicy {
    AcceleratorPolicy::parse(std::env::var("BITINF_CUDA").ok().as_deref())
}

/// Location and first version line of the `nvcc` executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolchainInfo {
    pub path: PathBuf,
    pub version: String,
}

/// Result summary of the CUDA device/driver probe tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverInfo {
    pub tool: String,
    pub summary: String,
}

/// Result of compile-time/feature/tool/driver probing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaProbe {
    /// `cfg!(feature = "cuda")` at compile time.
    pub compile_feature: bool,
    /// Effective `BITINF_CUDA` policy.
    pub policy: AcceleratorPolicy,
    /// `nvcc --version` result, when `nvcc` was found and ran successfully.
    pub toolchain: Option<ToolchainInfo>,
    /// `nvidia-smi` device summary, when it was found and ran successfully.
    pub driver: Option<DriverInfo>,
    /// Feature enabled, policy Auto, and both toolchain and driver probes passed.
    pub toolchain_ready: bool,
    /// Policy Auto and dynamic-loader prerequisites (libcuda/launcher/module)
    /// were discovered; actual module loading and execution happen in
    /// [`open_cuda_device`].
    pub execution_available: bool,
    /// Human-readable explanation of the probe outcome.
    pub detail: String,
}

fn run_tool(program: &Path, args: &[&str], needles: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .lines()
        .map(str::trim)
        .find(|line| {
            !line.is_empty()
                && (needles.is_empty() || needles.iter().any(|needle| line.contains(needle)))
        })
        .map(str::to_string)
}

fn find_nvcc() -> Option<ToolchainInfo> {
    let mut candidates = Vec::new();
    for variable in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(root) = std::env::var_os(variable) {
            candidates.push(PathBuf::from(root).join("bin").join("nvcc"));
        }
    }
    candidates.push(PathBuf::from("nvcc"));
    for candidate in candidates {
        if let Some(version) = run_tool(&candidate, &["--version"], &[]) {
            return Some(ToolchainInfo {
                path: candidate,
                version,
            });
        }
    }
    None
}

fn find_cuda_driver() -> Option<DriverInfo> {
    let tool = "nvidia-smi";
    let summary = run_tool(
        Path::new(tool),
        &[
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader",
        ],
        &[],
    )
    .or_else(|| run_tool(Path::new(tool), &["-L"], &[]))?;
    Some(DriverInfo {
        tool: tool.to_string(),
        summary,
    })
}

#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_int, c_void};

    #[cfg_attr(not(any(target_os = "macos", target_os = "ios")), link(name = "dl"))]
    extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlerror() -> *mut c_char;
    }

    pub const RTLD_NOW: c_int = 2;
}

#[cfg(windows)]
mod win {
    use std::ffi::{c_char, c_int, c_void};

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryW(name: *const u16) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        pub fn FreeLibrary(module: *mut c_void) -> c_int;
    }
}

#[cfg(windows)]
impl DynamicLibrary {
    unsafe fn open(name: &str) -> Result<Self, String> {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = std::ffi::OsStr::new(name)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let handle = win::LoadLibraryW(wide.as_ptr());
        if handle.is_null() {
            return Err(format!(
                "LoadLibraryW({name}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self { handle })
    }

    unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T, String> {
        let c_name = CString::new(name).map_err(|_| format!("symbol name contains NUL: {name}"))?;
        let symbol = win::GetProcAddress(self.handle, c_name.as_ptr());
        if symbol.is_null() {
            return Err(format!(
                "GetProcAddress({name}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(std::mem::transmute_copy(&symbol))
    }
}

#[cfg(windows)]
impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        unsafe {
            win::FreeLibrary(self.handle);
        }
    }
}

#[cfg(any(unix, windows))]
struct DynamicLibrary {
    handle: *mut c_void,
}

#[cfg(unix)]
impl DynamicLibrary {
    unsafe fn open(name: &str) -> Result<Self, String> {
        let c_name =
            CString::new(name).map_err(|_| format!("library name contains NUL: {name}"))?;
        let handle = dl::dlopen(c_name.as_ptr(), dl::RTLD_NOW);
        if handle.is_null() {
            let error = dl::dlerror();
            let message = if error.is_null() {
                "unknown dlopen error".to_string()
            } else {
                CStr::from_ptr(error).to_string_lossy().into_owned()
            };
            return Err(format!("dlopen({name}) failed: {message}"));
        }
        Ok(Self { handle })
    }

    unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T, String> {
        let c_name = CString::new(name).map_err(|_| format!("symbol name contains NUL: {name}"))?;
        let symbol = dl::dlsym(self.handle, c_name.as_ptr());
        if symbol.is_null() {
            let error = dl::dlerror();
            let message = if error.is_null() {
                "unknown dlsym error".to_string()
            } else {
                CStr::from_ptr(error).to_string_lossy().into_owned()
            };
            return Err(format!("dlsym({name}) failed: {message}"));
        }
        Ok(std::mem::transmute_copy(&symbol))
    }
}

#[cfg(unix)]
impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        unsafe {
            dl::dlclose(self.handle);
        }
    }
}

#[cfg(any(unix, windows))]
type MoeStepDeviceFn = unsafe extern "C" fn(
    u64,
    u64,
    *const u64,
    *const u64,
    *const u64,
    c_int,
    *const f32,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    u64,
    c_int,
    f32,
    u64,
    u64,
    u64,
    u64,
    u64,
    *mut f32,
    *mut c_char,
    usize,
) -> c_int;

#[cfg(any(unix, windows))]
type MoeTopkDeviceFn = unsafe extern "C" fn(
    u64,
    c_int,
    c_int,
    c_int,
    f32,
    u64,
    *mut c_int,
    *mut f32,
    *mut u32,
    *mut c_char,
    usize,
) -> c_int;

#[cfg(any(unix, windows))]
type MoeStepDeviceIndirectFn = unsafe extern "C" fn(
    *const f32,
    u64,
    u64,
    c_int,
    u64,
    u64,
    c_int,
    u64,
    u64,
    c_int,
    c_int,
    f32,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    u64,
    c_int,
    f32,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    *mut f32,
    *mut c_int,
    *mut f32,
    *mut u32,
    *mut c_char,
    usize,
) -> c_int;

#[cfg(any(unix, windows))]
type AttnDecodeStepFn = unsafe extern "C" fn(
    *const f32,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    f32,
    f32,
    c_int,
    *const c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    u64,
    *mut f32,
    *mut f32,
    *mut c_int,
    *mut c_char,
    usize,
) -> c_int;

#[cfg(any(unix, windows))]
type DeviceCopyFn = unsafe extern "C" fn(u64, u64, usize, *mut c_char, usize) -> c_int;

#[cfg(any(unix, windows))]
#[derive(Clone, Copy)]
struct CudaLaunchFns {
    load_module: unsafe extern "C" fn(*const c_void, *mut c_char, usize) -> c_int,
    unload_module: unsafe extern "C" fn(),
    gemv_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    matmul_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    gemv_quant_raw: unsafe extern "C" fn(
        *const u8,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    raw_upload: unsafe extern "C" fn(*const c_void, usize, *mut u64, *mut c_char, usize) -> c_int,
    raw_free: unsafe extern "C" fn(u64, *mut c_char, usize) -> c_int,
    gemv_quant_raw_device: unsafe extern "C" fn(
        u64,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    expert_fused_batch: unsafe extern "C" fn(
        *const u64,
        *const u64,
        *const u64,
        c_int,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    expert_grouped_batch: unsafe extern "C" fn(
        *const u64,
        *const u64,
        *const u64,
        c_int,
        *const c_int,
        *const c_int,
        *const f32,
        c_int,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    gemv_f32_device:
        unsafe extern "C" fn(u64, *const f32, *mut f32, c_int, c_int, *mut c_char, usize) -> c_int,
    gdn_update: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    gdn_update_device: unsafe extern "C" fn(
        u64,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    gdn_state_download: unsafe extern "C" fn(u64, *mut f32, usize, *mut c_char, usize) -> c_int,
    gemv_f32_dual_device: unsafe extern "C" fn(
        u64,
        u64,
        *const f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    gemv_f32_quad_device: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    gemv_f32_multi_device: unsafe extern "C" fn(
        u64,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    gemv_f32_quad_device_out: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        *const f32,
        u64,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    gemv_f32_device_input:
        unsafe extern "C" fn(u64, u64, *mut f32, c_int, c_int, *mut c_char, usize) -> c_int,
    gdn_step_device: unsafe extern "C" fn(
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        *const f32,
        *const f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        *mut c_char,
        usize,
    ) -> c_int,
    device_download: unsafe extern "C" fn(u64, *mut c_void, usize, *mut c_char, usize) -> c_int,
    device_upload: unsafe extern "C" fn(u64, *const c_void, usize, *mut c_char, usize) -> c_int,
    hc_read_f32: unsafe extern "C" fn(
        *const f32,
        u64,
        u64,
        u64,
        u64,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    moe_route_device: unsafe extern "C" fn(
        *const f32,
        u64,
        u64,
        c_int,
        u64,
        u64,
        c_int,
        u64,
        *mut f32,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    moe_step_device: MoeStepDeviceFn,
    moe_topk_device: MoeTopkDeviceFn,
    moe_step_device_indirect: MoeStepDeviceIndirectFn,
    attn_decode_step: AttnDecodeStepFn,
    device_copy: DeviceCopyFn,
    softmax_f32: unsafe extern "C" fn(*const f32, *mut f32, c_int, *mut c_char, usize) -> c_int,
    attention_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        *mut c_char,
        usize,
    ) -> c_int,
    rms_norm_f32: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        f32,
        *mut c_char,
        usize,
    ) -> c_int,
}

#[cfg(any(unix, windows))]
fn cuda_error_buffer(buffer: &[c_char]) -> String {
    let bytes: Vec<u8> = buffer
        .iter()
        .take_while(|&&value| value != 0)
        .map(|&value| value as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(any(unix, windows))]
fn open_named_library_with_override(
    env_value: Option<&str>,
    candidates: &[&str],
) -> Result<(String, DynamicLibrary), String> {
    let mut names = Vec::new();
    if let Some(value) = env_value {
        if !value.trim().is_empty() {
            names.push(value.to_string());
        }
    }
    if names.is_empty() {
        names.extend(candidates.iter().map(|name| (*name).to_string()));
    }
    let mut errors = Vec::new();
    for name in names {
        match unsafe { DynamicLibrary::open(&name) } {
            Ok(library) => return Ok((name, library)),
            Err(error) => errors.push(error),
        }
    }
    Err(format!(
        "library candidates {candidates:?} unavailable: {}",
        errors.join("; ")
    ))
}

#[cfg(any(unix, windows))]
fn open_named_library(
    env_var: &str,
    candidates: &[&str],
) -> Result<(String, DynamicLibrary), String> {
    let override_value = std::env::var(env_var).ok();
    open_named_library_with_override(override_value.as_deref(), candidates)
}

#[cfg(any(unix, windows))]
fn choose_existing_file(
    env_var: &str,
    env_value: Option<&str>,
    candidates: &[&str],
    exists: impl Fn(&Path) -> bool,
) -> Result<PathBuf, String> {
    if let Some(value) = env_value.map(str::trim).filter(|value| !value.is_empty()) {
        let path = PathBuf::from(value);
        if exists(&path) {
            return Ok(path);
        }
        return Err(format!("{env_var}={} does not exist", path.display()));
    }
    for candidate in candidates {
        let path = Path::new(candidate);
        if exists(path) {
            return Ok(path.to_path_buf());
        }
    }
    Err(format!(
        "{env_var} is not set and none of {candidates:?} exist"
    ))
}

#[cfg(any(unix, windows))]
fn find_existing_file(env_var: &str, candidates: &[&str]) -> Result<PathBuf, String> {
    let override_value = std::env::var(env_var).ok();
    choose_existing_file(env_var, override_value.as_deref(), candidates, |path| {
        path.exists()
    })
}

fn prepare_module_image(image: Vec<u8>, nul_terminate_non_elf: bool) -> Result<Vec<u8>, String> {
    if image.is_empty() {
        return Err("module image is empty".to_string());
    }
    let mut image = image;
    if nul_terminate_non_elf && !image.starts_with(b"\x7fELF") {
        image.push(0);
    }
    Ok(image)
}

#[cfg(any(unix, windows))]
fn read_module_image(env_var: &str, candidates: &[&str]) -> Result<(PathBuf, Vec<u8>), String> {
    let path = find_existing_file(env_var, candidates)?;
    let bytes = std::fs::read(&path)
        .map_err(|error| format!("failed to read module image {}: {error}", path.display()))?;
    let image = prepare_module_image(bytes, true)
        .map_err(|reason| format!("module image {}: {reason}", path.display()))?;
    Ok((path, image))
}

#[cfg(any(unix, windows))]
struct CudaDynamicRuntime {
    driver_name: String,
    _driver: DynamicLibrary,
    _launcher: DynamicLibrary,
    launcher_path: PathBuf,
    module_path: PathBuf,
    fns: CudaLaunchFns,
}

#[cfg(any(unix, windows))]
impl fmt::Debug for CudaDynamicRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaDynamicRuntime")
            .field("driver_name", &self.driver_name)
            .field("launcher_path", &self.launcher_path)
            .field("module_path", &self.module_path)
            .finish()
    }
}

#[cfg(any(unix, windows))]
impl Drop for CudaDynamicRuntime {
    fn drop(&mut self) {
        unsafe {
            (self.fns.unload_module)();
        }
    }
}

#[cfg(unix)]
const CUDA_DRIVER_CANDIDATES: &[&str] = &["libcuda.so.1", "libcuda.so", "libcuda.dylib"];
#[cfg(windows)]
const CUDA_DRIVER_CANDIDATES: &[&str] = &["nvcuda.dll"];
#[cfg(unix)]
const CUDA_LAUNCHER_CANDIDATES: &[&str] = &[
    "libbitinf_cuda_launch.so",
    "libbitinf_cuda_launch.dylib",
    "crates/bitinf-engine/cuda/libbitinf_cuda_launch.so",
    "crates/bitinf-engine/cuda/libbitinf_cuda_launch.dylib",
];
#[cfg(windows)]
const CUDA_LAUNCHER_CANDIDATES: &[&str] = &[
    "bitinf_cuda_launch.dll",
    "crates/bitinf-engine/cuda/bitinf_cuda_launch.dll",
];
#[cfg(unix)]
const CUDA_MODULE_CANDIDATES: &[&str] = &[
    "kernels.ptx",
    "kernels.cubin",
    "crates/bitinf-engine/cuda/kernels.ptx",
    "crates/bitinf-engine/cuda/kernels.cubin",
];
#[cfg(windows)]
const CUDA_MODULE_CANDIDATES: &[&str] = &[
    "kernels.cubin",
    "kernels.ptx",
    "crates/bitinf-engine/cuda/kernels.cubin",
    "crates/bitinf-engine/cuda/kernels.ptx",
];

#[cfg(any(unix, windows))]
impl CudaDynamicRuntime {
    fn project_symbols(library: &DynamicLibrary) -> Result<CudaLaunchFns, String> {
        Ok(unsafe {
            CudaLaunchFns {
                load_module: library.symbol("bi_cuda_load_module")?,
                unload_module: library.symbol("bi_cuda_unload_module")?,
                gemv_f32: library.symbol("bi_cuda_gemv_f32")?,
                matmul_f32: library.symbol("bi_cuda_matmul_f32")?,
                gemv_quant_raw: library.symbol("bi_cuda_gemv_quant_raw")?,
                raw_upload: library.symbol("bi_cuda_raw_upload")?,
                raw_free: library.symbol("bi_cuda_raw_free")?,
                gemv_quant_raw_device: library.symbol("bi_cuda_gemv_quant_raw_device")?,
                expert_fused_batch: library.symbol("bi_cuda_expert_fused_batch")?,
                expert_grouped_batch: library.symbol("bi_cuda_expert_grouped_batch")?,
                gemv_f32_device: library.symbol("bi_cuda_gemv_f32_device")?,
                softmax_f32: library.symbol("bi_cuda_softmax_f32")?,
                attention_f32: library.symbol("bi_cuda_attention_f32")?,
                rms_norm_f32: library.symbol("bi_cuda_rms_norm_f32")?,
                gdn_update: library.symbol("bi_cuda_gdn_update")?,
                gdn_update_device: library.symbol("bi_cuda_gdn_update_device")?,
                gdn_state_download: library.symbol("bi_cuda_gdn_state_download")?,
                gemv_f32_dual_device: library.symbol("bi_cuda_gemv_f32_dual_device")?,
                gemv_f32_quad_device: library.symbol("bi_cuda_gemv_f32_quad_device")?,
                gemv_f32_multi_device: library.symbol("bi_cuda_gemv_f32_multi_device")?,
                gemv_f32_quad_device_out: library.symbol("bi_cuda_gemv_f32_quad_device_out")?,
                gemv_f32_device_input: library.symbol("bi_cuda_gemv_f32_device_input")?,
                gdn_step_device: library.symbol("bi_cuda_gdn_step_device")?,
                device_download: library.symbol("bi_cuda_device_download")?,
                device_upload: library.symbol("bi_cuda_device_upload")?,
                hc_read_f32: library.symbol("bi_cuda_hc_read_f32")?,
                moe_route_device: library.symbol("bi_cuda_moe_route_device")?,
                moe_step_device: library.symbol("bi_cuda_moe_step_device")?,
                moe_topk_device: library.symbol("bi_cuda_moe_topk_device")?,
                moe_step_device_indirect: library.symbol("bi_cuda_moe_step_device_indirect")?,
                attn_decode_step: library.symbol("bi_cuda_attn_decode_step")?,
                device_copy: library.symbol("bi_cuda_device_copy")?,
            }
        })
    }

    fn load() -> Result<Self, String> {
        let (driver_name, driver) = open_named_library("BITINF_CUDA_LIB", CUDA_DRIVER_CANDIDATES)?;
        let launcher_path = find_existing_file("BITINF_CUDA_LAUNCHER", CUDA_LAUNCHER_CANDIDATES)?;
        let launcher_name = launcher_path.to_string_lossy().into_owned();
        let launcher = unsafe { DynamicLibrary::open(&launcher_name) }
            .map_err(|error| format!("CUDA launcher library unavailable: {error}"))?;
        let fns = Self::project_symbols(&launcher)
            .map_err(|error| format!("CUDA launcher symbols unavailable: {error}"))?;
        let (module_path, image) = read_module_image("BITINF_CUDA_MODULE", CUDA_MODULE_CANDIDATES)?;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (fns.load_module)(
                image.as_ptr().cast::<c_void>(),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(format!(
                "bi_cuda_load_module failed (code {code}): {}",
                cuda_error_buffer(&error_buffer)
            ));
        }
        Ok(Self {
            driver_name,
            _driver: driver,
            _launcher: launcher,
            launcher_path,
            module_path,
            fns,
        })
    }

    fn probe() -> Result<String, String> {
        let (driver_name, _driver) = open_named_library("BITINF_CUDA_LIB", CUDA_DRIVER_CANDIDATES)?;
        let launcher_path = find_existing_file("BITINF_CUDA_LAUNCHER", CUDA_LAUNCHER_CANDIDATES)?;
        let module_path = find_existing_file("BITINF_CUDA_MODULE", CUDA_MODULE_CANDIDATES)?;
        Ok(format!(
            "driver={driver_name}, launcher={}, module={}",
            launcher_path.display(),
            module_path.display()
        ))
    }

    fn launch_error(operation: &str, code: c_int, error_buffer: &[c_char]) -> CudaError {
        let detail = cuda_error_buffer(error_buffer);
        CudaError::Unavailable {
            detail: if detail.is_empty() {
                format!("CUDA launch `{operation}` failed with code {code}")
            } else {
                format!("CUDA launch `{operation}` failed (code {code}): {detail}")
            },
        }
    }

    fn gemv_quant_raw(
        &self,
        raw: &[u8],
        input: &[f32],
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        block_bytes: usize,
        dtype: i32,
        block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let rows_i = c_int::try_from(rows)
            .map_err(|_| CudaError::shape("gemv_quant_raw", format!("rows {rows} exceeds i32")))?;
        let cols_i = c_int::try_from(cols)
            .map_err(|_| CudaError::shape("gemv_quant_raw", format!("cols {cols} exceeds i32")))?;
        let blocks_i = c_int::try_from(blocks_per_row)
            .map_err(|_| CudaError::shape("gemv_quant_raw", "blocks_per_row exceeds i32"))?;
        let bytes_i = c_int::try_from(block_bytes)
            .map_err(|_| CudaError::shape("gemv_quant_raw", "block_bytes exceeds i32"))?;
        let elements_i = c_int::try_from(block_elements)
            .map_err(|_| CudaError::shape("gemv_quant_raw", "block_elements exceeds i32"))?;
        let mut out = vec![0.0f32; rows];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gemv_quant_raw)(
                raw.as_ptr(),
                input.as_ptr(),
                out.as_mut_ptr(),
                rows_i,
                cols_i,
                blocks_i,
                bytes_i,
                dtype,
                elements_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("gemv_quant_raw", code, &error_buffer));
        }
        Ok(out)
    }

    fn upload_raw(&self, data: &[u8]) -> Result<u64, CudaError> {
        let mut handle = 0u64;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.raw_upload)(
                data.as_ptr().cast::<c_void>(),
                data.len(),
                &mut handle,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("raw_upload", code, &error_buffer));
        }
        Ok(handle)
    }

    fn free_raw(&self, handle: u64) -> Result<(), CudaError> {
        let mut error_buffer = [0 as c_char; 512];
        let code =
            unsafe { (self.fns.raw_free)(handle, error_buffer.as_mut_ptr(), error_buffer.len()) };
        if code != 0 {
            return Err(Self::launch_error("raw_free", code, &error_buffer));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_quant_raw_device(
        &self,
        handle: u64,
        input: &[f32],
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        block_bytes: usize,
        dtype: i32,
        block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let rows_i = c_int::try_from(rows).map_err(|_| {
            CudaError::shape("gemv_quant_raw_device", format!("rows {rows} exceeds i32"))
        })?;
        let cols_i = c_int::try_from(cols).map_err(|_| {
            CudaError::shape("gemv_quant_raw_device", format!("cols {cols} exceeds i32"))
        })?;
        let blocks_i = c_int::try_from(blocks_per_row)
            .map_err(|_| CudaError::shape("gemv_quant_raw_device", "blocks_per_row exceeds i32"))?;
        let bytes_i = c_int::try_from(block_bytes)
            .map_err(|_| CudaError::shape("gemv_quant_raw_device", "block_bytes exceeds i32"))?;
        let elements_i = c_int::try_from(block_elements)
            .map_err(|_| CudaError::shape("gemv_quant_raw_device", "block_elements exceeds i32"))?;
        let mut out = vec![0.0f32; rows];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gemv_quant_raw_device)(
                handle,
                input.as_ptr(),
                out.as_mut_ptr(),
                rows_i,
                cols_i,
                blocks_i,
                bytes_i,
                dtype,
                elements_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(
                "gemv_quant_raw_device",
                code,
                &error_buffer,
            ));
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn expert_fused_batch(
        &self,
        gate_handles: &[u64],
        up_handles: &[u64],
        down_handles: &[u64],
        input: &[f32],
        hidden: usize,
        intermediate: usize,
        gu_dtype: i32,
        gu_block_bytes: usize,
        gu_block_elements: usize,
        down_dtype: i32,
        down_block_bytes: usize,
        down_block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let n_experts = gate_handles.len();
        if n_experts == 0 || up_handles.len() != n_experts || down_handles.len() != n_experts {
            return Err(CudaError::shape(
                "expert_fused_batch",
                "handle array lengths differ",
            ));
        }
        let n_i = c_int::try_from(n_experts)
            .map_err(|_| CudaError::shape("expert_fused_batch", "n_experts exceeds i32"))?;
        let hidden_i = c_int::try_from(hidden)
            .map_err(|_| CudaError::shape("expert_fused_batch", "hidden exceeds i32"))?;
        let intermediate_i = c_int::try_from(intermediate)
            .map_err(|_| CudaError::shape("expert_fused_batch", "intermediate exceeds i32"))?;
        let gu_blocks = c_int::try_from(hidden / gu_block_elements)
            .map_err(|_| CudaError::shape("expert_fused_batch", "gu blocks exceed i32"))?;
        let gu_bytes = c_int::try_from(gu_block_bytes)
            .map_err(|_| CudaError::shape("expert_fused_batch", "gu block bytes exceed i32"))?;
        let gu_elems = c_int::try_from(gu_block_elements)
            .map_err(|_| CudaError::shape("expert_fused_batch", "gu block elements exceed i32"))?;
        let down_blocks = c_int::try_from(intermediate / down_block_elements)
            .map_err(|_| CudaError::shape("expert_fused_batch", "down blocks exceed i32"))?;
        let down_bytes = c_int::try_from(down_block_bytes)
            .map_err(|_| CudaError::shape("expert_fused_batch", "down block bytes exceed i32"))?;
        let down_elems = c_int::try_from(down_block_elements).map_err(|_| {
            CudaError::shape("expert_fused_batch", "down block elements exceed i32")
        })?;
        let mut out = vec![0.0f32; n_experts.saturating_mul(hidden)];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.expert_fused_batch)(
                gate_handles.as_ptr(),
                up_handles.as_ptr(),
                down_handles.as_ptr(),
                n_i,
                input.as_ptr(),
                out.as_mut_ptr(),
                hidden_i,
                intermediate_i,
                gu_blocks,
                gu_bytes,
                gu_dtype,
                gu_elems,
                down_blocks,
                down_bytes,
                down_dtype,
                down_elems,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(
                "expert_fused_batch",
                code,
                &error_buffer,
            ));
        }
        Ok(out)
    }

    /// Grouped routed-expert batch: `group_offsets` has `n_groups + 1` entries
    /// (selections of group g are `group_offsets[g]..group_offsets[g + 1]`),
    /// `selection_rows[s]` is the token row read by selection s, `input` is
    /// `[tokens, hidden]` flattened and the result is `[n_selections, hidden]`
    /// in selection order.
    #[allow(clippy::too_many_arguments)]
    fn expert_grouped_batch(
        &self,
        gate_handles: &[u64],
        up_handles: &[u64],
        down_handles: &[u64],
        group_offsets: &[i32],
        selection_rows: &[i32],
        input: &[f32],
        tokens: usize,
        hidden: usize,
        intermediate: usize,
        gu_dtype: i32,
        gu_block_bytes: usize,
        gu_block_elements: usize,
        down_dtype: i32,
        down_block_bytes: usize,
        down_block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let operation = "expert_grouped_batch";
        let n_groups = gate_handles.len();
        if n_groups == 0
            || up_handles.len() != n_groups
            || down_handles.len() != n_groups
            || group_offsets.len() != n_groups + 1
        {
            return Err(CudaError::shape(
                operation,
                "handle and group offset lengths differ",
            ));
        }
        if group_offsets[0] != 0 {
            return Err(CudaError::shape(operation, "group offsets must start at 0"));
        }
        for pair in group_offsets.windows(2) {
            if pair[1] < pair[0] {
                return Err(CudaError::shape(
                    operation,
                    "group offsets must be monotonic",
                ));
            }
        }
        let n_selections = usize::try_from(group_offsets[n_groups])
            .map_err(|_| CudaError::shape(operation, "selection count is negative"))?;
        if n_selections == 0 || selection_rows.len() != n_selections {
            return Err(CudaError::shape(
                operation,
                "selection rows do not match the group offsets",
            ));
        }
        if tokens == 0 || hidden == 0 || intermediate == 0 {
            return Err(CudaError::shape(
                operation,
                "tokens, hidden and intermediate must be positive",
            ));
        }
        if gu_block_elements == 0 || down_block_elements == 0 {
            return Err(CudaError::shape(
                operation,
                "block elements must be positive",
            ));
        }
        if !hidden.is_multiple_of(gu_block_elements)
            || !intermediate.is_multiple_of(down_block_elements)
        {
            return Err(CudaError::shape(
                operation,
                "hidden/intermediate are not a multiple of the block elements",
            ));
        }
        if selection_rows
            .iter()
            .any(|&row| row < 0 || row as usize >= tokens)
        {
            return Err(CudaError::shape(
                operation,
                "selection row is outside the token batch",
            ));
        }
        let input_len = tokens
            .checked_mul(hidden)
            .ok_or_else(|| CudaError::shape(operation, "token batch shape overflow"))?;
        if input.len() != input_len {
            return Err(CudaError::shape(
                operation,
                format!(
                    "input has {} rows, expected {tokens} x {hidden}",
                    input.len()
                ),
            ));
        }
        if (n_groups as i64) * (intermediate as i64) > i32::MAX as i64
            || (n_groups as i64) * (hidden as i64) > i32::MAX as i64
        {
            return Err(CudaError::shape(operation, "launch grid exceeds i32"));
        }
        let groups_i = c_int::try_from(n_groups)
            .map_err(|_| CudaError::shape(operation, "group count exceeds i32"))?;
        let tokens_i = c_int::try_from(tokens)
            .map_err(|_| CudaError::shape(operation, "token count exceeds i32"))?;
        let selections_i = c_int::try_from(n_selections)
            .map_err(|_| CudaError::shape(operation, "selection count exceeds i32"))?;
        let hidden_i = c_int::try_from(hidden)
            .map_err(|_| CudaError::shape(operation, "hidden exceeds i32"))?;
        let intermediate_i = c_int::try_from(intermediate)
            .map_err(|_| CudaError::shape(operation, "intermediate exceeds i32"))?;
        let gu_blocks = c_int::try_from(hidden / gu_block_elements)
            .map_err(|_| CudaError::shape(operation, "gu blocks exceed i32"))?;
        let gu_bytes = c_int::try_from(gu_block_bytes)
            .map_err(|_| CudaError::shape(operation, "gu block bytes exceed i32"))?;
        let gu_elems = c_int::try_from(gu_block_elements)
            .map_err(|_| CudaError::shape(operation, "gu block elements exceed i32"))?;
        let down_blocks = c_int::try_from(intermediate / down_block_elements)
            .map_err(|_| CudaError::shape(operation, "down blocks exceed i32"))?;
        let down_bytes = c_int::try_from(down_block_bytes)
            .map_err(|_| CudaError::shape(operation, "down block bytes exceed i32"))?;
        let down_elems = c_int::try_from(down_block_elements)
            .map_err(|_| CudaError::shape(operation, "down block elements exceed i32"))?;
        let out_len = n_selections
            .checked_mul(hidden)
            .ok_or_else(|| CudaError::shape(operation, "output shape overflow"))?;
        let mut out = vec![0.0f32; out_len];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.expert_grouped_batch)(
                gate_handles.as_ptr(),
                up_handles.as_ptr(),
                down_handles.as_ptr(),
                groups_i,
                group_offsets.as_ptr(),
                selection_rows.as_ptr(),
                input.as_ptr(),
                tokens_i,
                selections_i,
                out.as_mut_ptr(),
                hidden_i,
                intermediate_i,
                gu_blocks,
                gu_bytes,
                gu_dtype,
                gu_elems,
                down_blocks,
                down_bytes,
                down_dtype,
                down_elems,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(
                "expert_grouped_batch",
                code,
                &error_buffer,
            ));
        }
        Ok(out)
    }

    fn gemv_f32_device(
        &self,
        handle: u64,
        vector: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let rows_i = c_int::try_from(rows)
            .map_err(|_| CudaError::shape("gemv_f32_device", format!("rows {rows} exceeds i32")))?;
        let cols_i = c_int::try_from(cols)
            .map_err(|_| CudaError::shape("gemv_f32_device", format!("cols {cols} exceeds i32")))?;
        let mut out = vec![0.0f32; rows];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gemv_f32_device)(
                handle,
                vector.as_ptr(),
                out.as_mut_ptr(),
                rows_i,
                cols_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("gemv_f32_device", code, &error_buffer));
        }
        Ok(out)
    }

    fn gemv_f32(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        let rows_i = c_int::try_from(rows)
            .map_err(|_| CudaError::shape("gemv_f32", format!("rows {rows} exceeds i32")))?;
        let cols_i = c_int::try_from(cols)
            .map_err(|_| CudaError::shape("gemv_f32", format!("cols {cols} exceeds i32")))?;
        let mut out = vec![0.0f32; rows];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gemv_f32)(
                matrix.as_ptr(),
                vector.as_ptr(),
                out.as_mut_ptr(),
                rows_i,
                cols_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("gemv_f32", code, &error_buffer));
        }
        Ok(out)
    }

    fn matmul_f32(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        rhs: &[f32],
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let rows_i = c_int::try_from(rows)
            .map_err(|_| CudaError::shape("matmul_f32", format!("rows {rows} exceeds i32")))?;
        let inner_i = c_int::try_from(inner)
            .map_err(|_| CudaError::shape("matmul_f32", format!("inner {inner} exceeds i32")))?;
        let cols_i = c_int::try_from(cols)
            .map_err(|_| CudaError::shape("matmul_f32", format!("cols {cols} exceeds i32")))?;
        let mut out = vec![0.0f32; rows * cols];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.matmul_f32)(
                lhs.as_ptr(),
                rhs.as_ptr(),
                out.as_mut_ptr(),
                rows_i,
                inner_i,
                cols_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("matmul_f32", code, &error_buffer));
        }
        Ok(out)
    }

    fn softmax_f32(&self, input: &[f32]) -> Result<Vec<f32>, CudaError> {
        let n = c_int::try_from(input.len()).map_err(|_| {
            CudaError::shape("softmax_f32", format!("n {} exceeds i32", input.len()))
        })?;
        let mut out = vec![0.0f32; input.len()];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.softmax_f32)(
                input.as_ptr(),
                out.as_mut_ptr(),
                n,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("softmax_f32", code, &error_buffer));
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_f32(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        queries: usize,
        keys: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Result<Vec<f32>, CudaError> {
        let queries_i = c_int::try_from(queries).map_err(|_| {
            CudaError::shape("attention_f32", format!("queries {queries} exceeds i32"))
        })?;
        let keys_i = c_int::try_from(keys)
            .map_err(|_| CudaError::shape("attention_f32", format!("keys {keys} exceeds i32")))?;
        let head_dim_i = c_int::try_from(head_dim).map_err(|_| {
            CudaError::shape("attention_f32", format!("head_dim {head_dim} exceeds i32"))
        })?;
        let mut out = vec![0.0f32; queries * head_dim];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.attention_f32)(
                query.as_ptr(),
                key.as_ptr(),
                value.as_ptr(),
                out.as_mut_ptr(),
                queries_i,
                keys_i,
                head_dim_i,
                scale,
                c_int::from(causal),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("attention_f32", code, &error_buffer));
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_update(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gates: &[f32],
        betas: &[f32],
        out: &mut [f32],
        key_heads: usize,
        value_heads: usize,
        state_size: usize,
        head_pairing: i32,
    ) -> Result<(), CudaError> {
        let key_heads_i = c_int::try_from(key_heads)
            .map_err(|_| CudaError::shape("gdn_update", "key_heads exceeds i32".to_string()))?;
        let value_heads_i = c_int::try_from(value_heads)
            .map_err(|_| CudaError::shape("gdn_update", "value_heads exceeds i32".to_string()))?;
        let state_size_i = c_int::try_from(state_size)
            .map_err(|_| CudaError::shape("gdn_update", "state_size exceeds i32".to_string()))?;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gdn_update)(
                state.as_mut_ptr(),
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                gates.as_ptr(),
                betas.as_ptr(),
                out.as_mut_ptr(),
                key_heads_i,
                value_heads_i,
                state_size_i,
                head_pairing,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("gdn_update", code, &error_buffer));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_update_device(
        &self,
        state_handle: u64,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gates: &[f32],
        betas: &[f32],
        out: &mut [f32],
        key_heads: usize,
        value_heads: usize,
        state_size: usize,
        head_pairing: i32,
    ) -> Result<(), CudaError> {
        let key_heads_i = c_int::try_from(key_heads).map_err(|_| {
            CudaError::shape("gdn_update_device", "key_heads exceeds i32".to_string())
        })?;
        let value_heads_i = c_int::try_from(value_heads).map_err(|_| {
            CudaError::shape("gdn_update_device", "value_heads exceeds i32".to_string())
        })?;
        let state_size_i = c_int::try_from(state_size).map_err(|_| {
            CudaError::shape("gdn_update_device", "state_size exceeds i32".to_string())
        })?;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gdn_update_device)(
                state_handle,
                q.as_ptr(),
                k.as_ptr(),
                v.as_ptr(),
                gates.as_ptr(),
                betas.as_ptr(),
                out.as_mut_ptr(),
                key_heads_i,
                value_heads_i,
                state_size_i,
                head_pairing,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("gdn_update_device", code, &error_buffer));
        }
        Ok(())
    }

    fn gdn_state_download(&self, state_handle: u64, state: &mut [f32]) -> Result<(), CudaError> {
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gdn_state_download)(
                state_handle,
                state.as_mut_ptr(),
                state.len() * std::mem::size_of::<f32>(),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(
                "gdn_state_download",
                code,
                &error_buffer,
            ));
        }
        Ok(())
    }

    fn gemv_f32_dual_device(
        &self,
        handle_a: u64,
        handle_b: u64,
        vector: &[f32],
        rows_a: usize,
        rows_b: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
        let rows_a_i = c_int::try_from(rows_a).map_err(|_| {
            CudaError::shape("gemv_f32_dual_device", "rows_a exceeds i32".to_string())
        })?;
        let rows_b_i = c_int::try_from(rows_b).map_err(|_| {
            CudaError::shape("gemv_f32_dual_device", "rows_b exceeds i32".to_string())
        })?;
        let cols_i = c_int::try_from(cols).map_err(|_| {
            CudaError::shape("gemv_f32_dual_device", "cols exceeds i32".to_string())
        })?;
        let mut out_a = vec![0.0f32; rows_a];
        let mut out_b = vec![0.0f32; rows_b];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gemv_f32_dual_device)(
                handle_a,
                handle_b,
                vector.as_ptr(),
                out_a.as_mut_ptr(),
                out_b.as_mut_ptr(),
                rows_a_i,
                rows_b_i,
                cols_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(
                "gemv_f32_dual_device",
                code,
                &error_buffer,
            ));
        }
        Ok((out_a, out_b))
    }

    /// Run two to four dense-matrix GEMVs that share one input vector in a
    /// single kernel launch. `rows[i] == 0` marks an unused trailing matrix
    /// (rows_a and rows_b must be positive). Outputs are returned
    /// concatenated in matrix order, so callers split `rows.len()` chunks.
    fn gemv_f32_quad_device(
        &self,
        handles: [u64; 4],
        rows: [usize; 4],
        vector: &[f32],
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let total_rows = rows
            .iter()
            .try_fold(0usize, |sum, &value| sum.checked_add(value))
            .ok_or_else(|| {
                CudaError::shape("gemv_f32_quad_device", "total rows overflow".to_string())
            })?;
        let rows_i = rows
            .iter()
            .map(|&value| {
                c_int::try_from(value).map_err(|_| {
                    CudaError::shape("gemv_f32_quad_device", format!("rows {value} exceeds i32"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cols_i = c_int::try_from(cols).map_err(|_| {
            CudaError::shape("gemv_f32_quad_device", "cols exceeds i32".to_string())
        })?;
        let mut out = vec![0.0f32; total_rows];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gemv_f32_quad_device)(
                handles[0],
                handles[1],
                handles[2],
                handles[3],
                vector.as_ptr(),
                out.as_mut_ptr(),
                rows_i[0],
                rows_i[1],
                rows_i[2],
                rows_i[3],
                cols_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(
                "gemv_f32_quad_device",
                code,
                &error_buffer,
            ));
        }
        Ok(out)
    }

    fn gemv_f32_multi_device(
        &self,
        handle: u64,
        vectors: &[f32],
        tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let tokens_i = c_int::try_from(tokens).map_err(|_| {
            CudaError::shape("gemv_f32_multi_device", "tokens exceeds i32".to_string())
        })?;
        let rows_i = c_int::try_from(rows).map_err(|_| {
            CudaError::shape("gemv_f32_multi_device", "rows exceeds i32".to_string())
        })?;
        let cols_i = c_int::try_from(cols).map_err(|_| {
            CudaError::shape("gemv_f32_multi_device", "cols exceeds i32".to_string())
        })?;
        let mut out = vec![0.0f32; tokens * rows];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gemv_f32_multi_device)(
                handle,
                vectors.as_ptr(),
                out.as_mut_ptr(),
                tokens_i,
                rows_i,
                cols_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(
                "gemv_f32_multi_device",
                code,
                &error_buffer,
            ));
        }
        Ok(out)
    }

    /// Run the two-to-four-matrix GEMV whose output stays in the device buffer
    /// `out_handle`. Only the input vector is copied H2D; this call neither
    /// synchronizes nor copies the result back.
    fn gemv_f32_quad_device_out(
        &self,
        handles: [u64; 4],
        rows: [usize; 4],
        vector: &[f32],
        cols: usize,
        out_handle: u64,
    ) -> Result<(), CudaError> {
        let rows_i = rows
            .iter()
            .map(|&value| {
                c_int::try_from(value).map_err(|_| {
                    CudaError::shape(
                        "gemv_f32_quad_device_out",
                        format!("rows {value} exceeds i32"),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cols_i = c_int::try_from(cols).map_err(|_| {
            CudaError::shape("gemv_f32_quad_device_out", "cols exceeds i32".to_string())
        })?;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gemv_f32_quad_device_out)(
                handles[0],
                handles[1],
                handles[2],
                handles[3],
                vector.as_ptr(),
                out_handle,
                rows_i[0],
                rows_i[1],
                rows_i[2],
                rows_i[3],
                cols_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(
                "gemv_f32_quad_device_out",
                code,
                &error_buffer,
            ));
        }
        Ok(())
    }

    /// Run a dense F32 GEMV whose input vector already lives in device memory
    /// and copy the result back to host with one synchronize.
    fn gemv_f32_device_input(
        &self,
        handle: u64,
        input_handle: u64,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let rows_i = c_int::try_from(rows).map_err(|_| {
            CudaError::shape("gemv_f32_device_input", format!("rows {rows} exceeds i32"))
        })?;
        let cols_i = c_int::try_from(cols).map_err(|_| {
            CudaError::shape("gemv_f32_device_input", "cols exceeds i32".to_string())
        })?;
        let mut out = vec![0.0f32; rows];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gemv_f32_device_input)(
                handle,
                input_handle,
                out.as_mut_ptr(),
                rows_i,
                cols_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(
                "gemv_f32_device_input",
                code,
                &error_buffer,
            ));
        }
        Ok(out)
    }

    /// Launch the two-kernel device-resident GDN decode step. All activation
    /// buffers are device handles; gates/betas are passed by value in the
    /// kernel parameter buffer. No synchronize or copy-back happens here.
    #[allow(clippy::too_many_arguments)]
    fn gdn_step_device(
        &self,
        state_handle: u64,
        history_handle: u64,
        proj_handle: u64,
        mixed_handle: u64,
        norm_weight_handle: u64,
        conv_weight_handle: u64,
        out_handle: u64,
        gates: &[f32],
        betas: &[f32],
        key_heads: usize,
        value_heads: usize,
        state_size: usize,
        conv_kernel: usize,
        head_pairing: i32,
        l2_eps: f32,
        rms_eps: f32,
    ) -> Result<(), CudaError> {
        let key_heads_i = c_int::try_from(key_heads).map_err(|_| {
            CudaError::shape("gdn_step_device", "key_heads exceeds i32".to_string())
        })?;
        let value_heads_i = c_int::try_from(value_heads).map_err(|_| {
            CudaError::shape("gdn_step_device", "value_heads exceeds i32".to_string())
        })?;
        let state_size_i = c_int::try_from(state_size).map_err(|_| {
            CudaError::shape("gdn_step_device", "state_size exceeds i32".to_string())
        })?;
        let conv_kernel_i = c_int::try_from(conv_kernel).map_err(|_| {
            CudaError::shape("gdn_step_device", "conv_kernel exceeds i32".to_string())
        })?;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.gdn_step_device)(
                state_handle,
                history_handle,
                proj_handle,
                mixed_handle,
                norm_weight_handle,
                conv_weight_handle,
                out_handle,
                gates.as_ptr(),
                betas.as_ptr(),
                key_heads_i,
                value_heads_i,
                state_size_i,
                conv_kernel_i,
                head_pairing,
                l2_eps,
                rms_eps,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("gdn_step_device", code, &error_buffer));
        }
        Ok(())
    }

    /// Synchronize once and copy an arbitrary device buffer back to host.
    fn device_download(&self, handle: u64, out: &mut [u8]) -> Result<(), CudaError> {
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.device_download)(
                handle,
                out.as_mut_ptr().cast::<c_void>(),
                out.len(),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("device_download", code, &error_buffer));
        }
        Ok(())
    }

    /// Copy host bytes into an existing device buffer (no allocation).
    fn device_upload(&self, handle: u64, data: &[u8]) -> Result<(), CudaError> {
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.device_upload)(
                handle,
                data.as_ptr().cast::<c_void>(),
                data.len(),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("device_upload", code, &error_buffer));
        }
        Ok(())
    }

    /// Fused hyper-connection (GatedResidual) read chain: grouped RMSNorm,
    /// down + SiLU, inject projection and up + gate + stream mean on the device.
    /// One H2D of the residual and one synchronize + D2H of the packed
    /// `[mixed | inject]` output. `inject_handle == 0` selects the inject-free
    /// final mixer.
    #[allow(clippy::too_many_arguments)]
    fn hc_read_f32(
        &self,
        residual: &[f32],
        norm_weight_handle: u64,
        down_handle: u64,
        up_handle: u64,
        inject_handle: u64,
        out: &mut [f32],
        num_streams: usize,
        hidden_size: usize,
        low_rank: usize,
        rms_eps: f32,
        bf16_activations: bool,
    ) -> Result<(), CudaError> {
        const OP: &str = "hc_read_f32";
        if num_streams == 0 || hidden_size == 0 || low_rank == 0 {
            return Err(CudaError::shape(
                OP,
                "streams, hidden_size, and low_rank must be nonzero".to_string(),
            ));
        }
        let hc_dim = num_streams
            .checked_mul(hidden_size)
            .ok_or_else(|| CudaError::shape(OP, "streams * hidden_size overflowed".to_string()))?;
        if residual.len() != hc_dim {
            return Err(CudaError::shape(
                OP,
                format!("residual has {} values, expected {hc_dim}", residual.len()),
            ));
        }
        let has_inject = inject_handle != 0;
        let expected_out = hidden_size + if has_inject { num_streams } else { 0 };
        if out.len() != expected_out {
            return Err(CudaError::shape(
                OP,
                format!("output has {} values, expected {expected_out}", out.len()),
            ));
        }
        if norm_weight_handle == 0 || down_handle == 0 || up_handle == 0 {
            return Err(CudaError::shape(
                OP,
                "norm/down/up handles must be nonzero".to_string(),
            ));
        }
        if !rms_eps.is_finite() || rms_eps <= 0.0 {
            return Err(CudaError::invalid(
                OP,
                format!("rms_eps must be finite and positive, got {rms_eps}"),
            ));
        }
        let num_streams_i = c_int::try_from(num_streams)
            .map_err(|_| CudaError::shape(OP, format!("streams {num_streams} exceeds i32")))?;
        let hidden_size_i = c_int::try_from(hidden_size)
            .map_err(|_| CudaError::shape(OP, format!("hidden_size {hidden_size} exceeds i32")))?;
        let low_rank_i = c_int::try_from(low_rank)
            .map_err(|_| CudaError::shape(OP, format!("low_rank {low_rank} exceeds i32")))?;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.hc_read_f32)(
                residual.as_ptr(),
                norm_weight_handle,
                down_handle,
                up_handle,
                inject_handle,
                c_int::from(has_inject),
                out.as_mut_ptr(),
                num_streams_i,
                hidden_size_i,
                low_rank_i,
                rms_eps,
                c_int::from(bf16_activations),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(OP, code, &error_buffer));
        }
        Ok(())
    }

    /// Single-token MoE device chain, step 1: copy `input` into `input_handle`
    /// and run the quad GEMV for `[router logits | shared gate | shared up]`
    /// into `out_handle`; only the router rows come back to `logits_out` after
    /// one synchronize.
    #[allow(clippy::too_many_arguments)]
    fn moe_route_device(
        &self,
        input: &[f32],
        input_handle: u64,
        router_handle: u64,
        router_rows: usize,
        shared_gate_handle: u64,
        shared_up_handle: u64,
        shared_rows: usize,
        out_handle: u64,
        logits_out: &mut [f32],
        hidden: usize,
    ) -> Result<(), CudaError> {
        const OP: &str = "moe_route_device";
        if input_handle == 0
            || router_handle == 0
            || shared_gate_handle == 0
            || shared_up_handle == 0
            || out_handle == 0
        {
            return Err(CudaError::shape(
                OP,
                "device handles must be nonzero".to_string(),
            ));
        }
        if hidden == 0 || router_rows == 0 || shared_rows == 0 {
            return Err(CudaError::shape(
                OP,
                "hidden, router_rows, and shared_rows must be nonzero".to_string(),
            ));
        }
        if input.len() != hidden {
            return Err(CudaError::shape(
                OP,
                format!("input has {} values, expected {hidden}", input.len()),
            ));
        }
        if logits_out.len() != router_rows {
            return Err(CudaError::shape(
                OP,
                format!(
                    "logits output has {} values, expected {router_rows}",
                    logits_out.len()
                ),
            ));
        }
        let router_rows_i = c_int::try_from(router_rows)
            .map_err(|_| CudaError::shape(OP, format!("router_rows {router_rows} exceeds i32")))?;
        let shared_rows_i = c_int::try_from(shared_rows)
            .map_err(|_| CudaError::shape(OP, format!("shared_rows {shared_rows} exceeds i32")))?;
        let hidden_i = c_int::try_from(hidden)
            .map_err(|_| CudaError::shape(OP, format!("hidden {hidden} exceeds i32")))?;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.moe_route_device)(
                input.as_ptr(),
                input_handle,
                router_handle,
                router_rows_i,
                shared_gate_handle,
                shared_up_handle,
                shared_rows_i,
                out_handle,
                logits_out.as_mut_ptr(),
                hidden_i,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(OP, code, &error_buffer));
        }
        Ok(())
    }

    /// Single-token MoE device chain, step 2: shared activation + down, routed
    /// expert gate/up + down from the device input, and the rank-ordered
    /// weighted combine with the optionally scalar-gated shared output. One
    /// synchronize and one D2H of the combined vector.
    #[allow(clippy::too_many_arguments)]
    fn moe_step_device(
        &self,
        input_handle: u64,
        proj_handle: u64,
        gate_handles: &[u64],
        up_handles: &[u64],
        down_handles: &[u64],
        weights: &[f32],
        hidden: usize,
        intermediate: usize,
        router_rows: usize,
        gu: MoeExpertGeometry,
        down: MoeExpertGeometry,
        shared_down_handle: u64,
        shared_scale: Option<f32>,
        buffers: MoeStepBuffers,
        out: &mut [f32],
    ) -> Result<(), CudaError> {
        const OP: &str = "moe_step_device";
        let top_k = gate_handles.len();
        if top_k == 0 || top_k > MOE_DEVICE_MAX_TOP_K {
            return Err(CudaError::shape(
                OP,
                format!("top_k {top_k} must be in 1..={MOE_DEVICE_MAX_TOP_K}"),
            ));
        }
        if up_handles.len() != top_k || down_handles.len() != top_k || weights.len() != top_k {
            return Err(CudaError::shape(
                OP,
                format!(
                    "handle/weight lengths gate={top_k} up={} down={} weights={} must match",
                    up_handles.len(),
                    down_handles.len(),
                    weights.len()
                ),
            ));
        }
        if hidden == 0 || intermediate == 0 || router_rows == 0 {
            return Err(CudaError::shape(
                OP,
                "hidden, intermediate, and router_rows must be nonzero".to_string(),
            ));
        }
        if out.len() != hidden {
            return Err(CudaError::shape(
                OP,
                format!("output has {} values, expected {hidden}", out.len()),
            ));
        }
        if input_handle == 0
            || proj_handle == 0
            || shared_down_handle == 0
            || buffers.intermediate_handle == 0
            || buffers.expert_out_handle == 0
            || buffers.shared_act_handle == 0
            || buffers.shared_out_handle == 0
            || buffers.combined_handle == 0
        {
            return Err(CudaError::shape(
                OP,
                "device handles must be nonzero".to_string(),
            ));
        }
        for (name, geometry, width) in [("gate/up", gu, hidden), ("down", down, intermediate)] {
            if geometry.block_bytes == 0 || geometry.block_elements == 0 {
                return Err(CudaError::shape(
                    OP,
                    format!("{name} block bytes/elements must be nonzero"),
                ));
            }
            if !width.is_multiple_of(geometry.block_elements) {
                return Err(CudaError::shape(
                    OP,
                    format!(
                        "{name} block elements {} do not divide width {width}",
                        geometry.block_elements
                    ),
                ));
            }
        }
        if !matches!(gu.dtype, 18 | 20 | 21 | 22 | 23 | 42)
            || !matches!(down.dtype, 18 | 20 | 21 | 22 | 23 | 42)
        {
            return Err(CudaError::invalid(
                OP,
                "unsupported quantized expert dtype".to_string(),
            ));
        }
        if let Some(scale) = shared_scale {
            if !scale.is_finite() {
                return Err(CudaError::invalid(
                    OP,
                    format!("shared_scale must be finite, got {scale}"),
                ));
            }
        }
        let to_i32 = |name: &str, value: usize| -> Result<c_int, CudaError> {
            c_int::try_from(value)
                .map_err(|_| CudaError::shape(OP, format!("{name} {value} exceeds i32")))
        };
        let hidden_i = to_i32("hidden", hidden)?;
        let intermediate_i = to_i32("intermediate", intermediate)?;
        let router_rows_i = to_i32("router_rows", router_rows)?;
        let n_experts_i = to_i32("top_k", top_k)?;
        let gu_blocks_i = to_i32("gu_blocks_per_row", hidden / gu.block_elements)?;
        let gu_block_bytes_i = to_i32("gu_block_bytes", gu.block_bytes)?;
        let gu_block_elements_i = to_i32("gu_block_elements", gu.block_elements)?;
        let down_blocks_i = to_i32("down_blocks_per_row", intermediate / down.block_elements)?;
        let down_block_bytes_i = to_i32("down_block_bytes", down.block_bytes)?;
        let down_block_elements_i = to_i32("down_block_elements", down.block_elements)?;
        let has_shared_scale = c_int::from(shared_scale.is_some());
        let shared_scale = shared_scale.unwrap_or(0.0);
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.moe_step_device)(
                input_handle,
                proj_handle,
                gate_handles.as_ptr(),
                up_handles.as_ptr(),
                down_handles.as_ptr(),
                n_experts_i,
                weights.as_ptr(),
                hidden_i,
                intermediate_i,
                router_rows_i,
                gu_blocks_i,
                gu_block_bytes_i,
                gu.dtype,
                gu_block_elements_i,
                down_blocks_i,
                down_block_bytes_i,
                down.dtype,
                down_block_elements_i,
                shared_down_handle,
                has_shared_scale,
                shared_scale,
                buffers.intermediate_handle,
                buffers.expert_out_handle,
                buffers.shared_act_handle,
                buffers.shared_out_handle,
                buffers.combined_handle,
                out.as_mut_ptr(),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(OP, code, &error_buffer));
        }
        Ok(())
    }

    /// Device top-k + weight kernel over `logits_handle` with the per-layer
    /// handle table (`gate[n] | up[n] | down[n]` u64). Returns the status word
    /// (0 ok, 1 missing resident handle, 2 non-finite logits).
    #[allow(clippy::too_many_arguments)]
    fn moe_topk_device(
        &self,
        logits_handle: u64,
        num_experts: usize,
        top_k: usize,
        normalize_top_k_weights: bool,
        expert_weight_scale: f32,
        handle_table_handle: u64,
        ids_out: &mut [i32],
        weights_out: &mut [f32],
    ) -> Result<u32, CudaError> {
        const OP: &str = "moe_topk_device";
        if logits_handle == 0 || handle_table_handle == 0 {
            return Err(CudaError::shape(
                OP,
                "device handles must be nonzero".to_string(),
            ));
        }
        if top_k == 0
            || top_k > MOE_DEVICE_MAX_TOP_K
            || num_experts == 0
            || num_experts > MOE_INDIRECT_MAX_ROUTER_EXPERTS
            || top_k > num_experts
        {
            return Err(CudaError::shape(
                OP,
                format!("invalid num_experts={num_experts} top_k={top_k}"),
            ));
        }
        if ids_out.len() != top_k || weights_out.len() != top_k {
            return Err(CudaError::shape(
                OP,
                format!(
                    "ids/weights outputs have {} / {} entries, expected {top_k}",
                    ids_out.len(),
                    weights_out.len()
                ),
            ));
        }
        if !expert_weight_scale.is_finite() {
            return Err(CudaError::invalid(
                OP,
                format!("expert_weight_scale must be finite, got {expert_weight_scale}"),
            ));
        }
        let num_experts_i = c_int::try_from(num_experts)
            .map_err(|_| CudaError::shape(OP, format!("num_experts {num_experts} exceeds i32")))?;
        let top_k_i = c_int::try_from(top_k)
            .map_err(|_| CudaError::shape(OP, format!("top_k {top_k} exceeds i32")))?;
        let mut status = 0u32;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.moe_topk_device)(
                logits_handle,
                num_experts_i,
                top_k_i,
                c_int::from(normalize_top_k_weights),
                expert_weight_scale,
                handle_table_handle,
                ids_out.as_mut_ptr(),
                weights_out.as_mut_ptr(),
                &mut status,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(OP, code, &error_buffer));
        }
        Ok(status)
    }

    /// Fully device-resident MoE step: input upload, router/shared quad GEMV,
    /// device top-k + weights, shared act/down, indexed routed experts from the
    /// per-layer handle table, combine, then one synchronize and D2H of
    /// `out`/`ids`/`weights`/status.
    #[allow(clippy::too_many_arguments)]
    fn moe_step_device_indirect(
        &self,
        input: &[f32],
        input_handle: u64,
        router_handle: u64,
        router_rows: usize,
        shared_gate_handle: u64,
        shared_up_handle: u64,
        shared_rows: usize,
        proj_handle: u64,
        top_k: usize,
        normalize_top_k_weights: bool,
        expert_weight_scale: f32,
        hidden: usize,
        intermediate: usize,
        gu: MoeExpertGeometry,
        down: MoeExpertGeometry,
        shared_down_handle: u64,
        shared_scale: Option<f32>,
        indirect: MoeIndirectBuffers,
        buffers: MoeStepBuffers,
        out: &mut [f32],
        ids_out: &mut [i32],
        weights_out: &mut [f32],
    ) -> Result<u32, CudaError> {
        const OP: &str = "moe_step_device_indirect";
        if hidden == 0 || intermediate == 0 || router_rows == 0 || shared_rows != intermediate {
            return Err(CudaError::shape(
                OP,
                "hidden, intermediate, router_rows must be nonzero and shared_rows must equal intermediate"
                    .to_string(),
            ));
        }
        if top_k == 0
            || top_k > MOE_DEVICE_MAX_TOP_K
            || top_k > router_rows
            || router_rows > MOE_INDIRECT_MAX_ROUTER_EXPERTS
        {
            return Err(CudaError::shape(
                OP,
                format!("invalid router_rows={router_rows} top_k={top_k}"),
            ));
        }
        if input.len() != hidden || out.len() != hidden {
            return Err(CudaError::shape(
                OP,
                format!(
                    "input has {} values and output has {} values, expected {hidden}",
                    input.len(),
                    out.len()
                ),
            ));
        }
        if ids_out.len() != top_k || weights_out.len() != top_k {
            return Err(CudaError::shape(
                OP,
                format!(
                    "ids/weights outputs have {} / {} entries, expected {top_k}",
                    ids_out.len(),
                    weights_out.len()
                ),
            ));
        }
        if input_handle == 0
            || router_handle == 0
            || shared_gate_handle == 0
            || shared_up_handle == 0
            || proj_handle == 0
            || shared_down_handle == 0
            || indirect.ids_handle == 0
            || indirect.weights_handle == 0
            || indirect.status_handle == 0
            || indirect.handle_table_handle == 0
            || buffers.intermediate_handle == 0
            || buffers.expert_out_handle == 0
            || buffers.shared_act_handle == 0
            || buffers.shared_out_handle == 0
            || buffers.combined_handle == 0
        {
            return Err(CudaError::shape(
                OP,
                "device handles must be nonzero".to_string(),
            ));
        }
        for (name, geometry, width) in [("gate/up", gu, hidden), ("down", down, intermediate)] {
            if geometry.block_bytes == 0 || geometry.block_elements == 0 {
                return Err(CudaError::shape(
                    OP,
                    format!("{name} block bytes/elements must be nonzero"),
                ));
            }
            if !width.is_multiple_of(geometry.block_elements) {
                return Err(CudaError::shape(
                    OP,
                    format!(
                        "{name} block elements {} do not divide width {width}",
                        geometry.block_elements
                    ),
                ));
            }
        }
        if !matches!(gu.dtype, 18 | 20 | 21 | 22 | 23 | 42)
            || !matches!(down.dtype, 18 | 20 | 21 | 22 | 23 | 42)
        {
            return Err(CudaError::invalid(
                OP,
                "unsupported quantized expert dtype".to_string(),
            ));
        }
        if let Some(scale) = shared_scale {
            if !scale.is_finite() {
                return Err(CudaError::invalid(
                    OP,
                    format!("shared_scale must be finite, got {scale}"),
                ));
            }
        }
        if !expert_weight_scale.is_finite() {
            return Err(CudaError::invalid(
                OP,
                format!("expert_weight_scale must be finite, got {expert_weight_scale}"),
            ));
        }
        let to_i32 = |name: &str, value: usize| -> Result<c_int, CudaError> {
            c_int::try_from(value)
                .map_err(|_| CudaError::shape(OP, format!("{name} {value} exceeds i32")))
        };
        let hidden_i = to_i32("hidden", hidden)?;
        let intermediate_i = to_i32("intermediate", intermediate)?;
        let router_rows_i = to_i32("router_rows", router_rows)?;
        let shared_rows_i = to_i32("shared_rows", shared_rows)?;
        let top_k_i = to_i32("top_k", top_k)?;
        let gu_blocks_i = to_i32("gu_blocks_per_row", hidden / gu.block_elements)?;
        let gu_block_bytes_i = to_i32("gu_block_bytes", gu.block_bytes)?;
        let gu_block_elements_i = to_i32("gu_block_elements", gu.block_elements)?;
        let down_blocks_i = to_i32("down_blocks_per_row", intermediate / down.block_elements)?;
        let down_block_bytes_i = to_i32("down_block_bytes", down.block_bytes)?;
        let down_block_elements_i = to_i32("down_block_elements", down.block_elements)?;
        let has_shared_scale = c_int::from(shared_scale.is_some());
        let shared_scale = shared_scale.unwrap_or(0.0);
        let mut status = 0u32;
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.moe_step_device_indirect)(
                input.as_ptr(),
                input_handle,
                router_handle,
                router_rows_i,
                shared_gate_handle,
                shared_up_handle,
                shared_rows_i,
                proj_handle,
                indirect.handle_table_handle,
                top_k_i,
                c_int::from(normalize_top_k_weights),
                expert_weight_scale,
                hidden_i,
                intermediate_i,
                gu_blocks_i,
                gu_block_bytes_i,
                gu.dtype,
                gu_block_elements_i,
                down_blocks_i,
                down_block_bytes_i,
                down.dtype,
                down_block_elements_i,
                shared_down_handle,
                has_shared_scale,
                shared_scale,
                indirect.ids_handle,
                indirect.weights_handle,
                indirect.status_handle,
                buffers.intermediate_handle,
                buffers.expert_out_handle,
                buffers.shared_act_handle,
                buffers.shared_out_handle,
                buffers.combined_handle,
                out.as_mut_ptr(),
                ids_out.as_mut_ptr(),
                weights_out.as_mut_ptr(),
                &mut status,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(OP, code, &error_buffer));
        }
        Ok(status)
    }

    /// Run the fused single-token attention decode chain: Q/K/V quad GEMV with
    /// device output -> QK RMSNorm + RoPE/M-RoPE + optional fp16 rounding + KV
    /// append -> GQA decode attention + sigmoid query gate -> o_proj GEMV over
    /// the device-resident attended vector. One synchronize, then the output,
    /// the new KV cache slot and the per-head softmax status words return to
    /// the host. A non-zero status word (the host `softmax` error) fails the
    /// call so the caller runs the reference path and reports the same error.
    fn attn_decode_step(&self, step: AttnDecodeStep<'_>) -> Result<(), CudaError> {
        const OP: &str = "attn_decode_step";
        let AttnDecodeStep {
            input,
            handles,
            geometry,
            mrope_sections,
            mrope_positions,
            out,
            kv_slot_out,
            status_out,
        } = step;
        if geometry.hidden == 0
            || geometry.num_heads == 0
            || geometry.num_kv_heads == 0
            || geometry.head_dim == 0
            || geometry.head_dim > 1024
            || geometry.num_heads + geometry.num_kv_heads > 1024
            || !geometry.num_heads.is_multiple_of(geometry.num_kv_heads)
            || geometry.rotary_dim == 0
            || geometry.rotary_dim > geometry.head_dim
            || !geometry.rotary_dim.is_multiple_of(2)
            || geometry.kv_capacity == 0
            || geometry.position >= geometry.kv_capacity
            || !geometry.rms_eps.is_finite()
            || geometry.rms_eps <= 0.0
            || !geometry.scale.is_finite()
            || geometry.scale <= 0.0
        {
            return Err(CudaError::shape(
                OP,
                format!("invalid attention decode geometry: {geometry:?}"),
            ));
        }
        let hidden = geometry.hidden;
        let num_heads = geometry.num_heads;
        let num_kv_heads = geometry.num_kv_heads;
        let head_dim = geometry.head_dim;
        let kv_width = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| CudaError::shape(OP, "kv width overflow".to_string()))?;
        if input.len() != hidden || out.len() != hidden {
            return Err(CudaError::shape(
                OP,
                format!(
                    "input has {} and output has {} values, expected {hidden}",
                    input.len(),
                    out.len()
                ),
            ));
        }
        if kv_slot_out.len() != 2 * kv_width || status_out.len() != num_heads {
            return Err(CudaError::shape(
                OP,
                format!(
                    "kv slot has {} values (expected {}) and status has {} words (expected {num_heads})",
                    kv_slot_out.len(),
                    2 * kv_width,
                    status_out.len()
                ),
            ));
        }
        if handles.q_proj == 0
            || handles.k_proj == 0
            || handles.v_proj == 0
            || handles.o_proj == 0
            || handles.q_norm == 0
            || handles.k_norm == 0
            || handles.inv_freq == 0
            || handles.cache_k == 0
            || handles.cache_v == 0
            || handles.proj == 0
            || handles.query == 0
            || handles.attended == 0
            || handles.scores == 0
            || handles.status == 0
        {
            return Err(CudaError::shape(
                OP,
                "device handles must be nonzero".to_string(),
            ));
        }
        let to_i32 = |name: &str, value: usize| -> Result<c_int, CudaError> {
            c_int::try_from(value)
                .map_err(|_| CudaError::shape(OP, format!("{name} {value} exceeds i32")))
        };
        let hidden_i = to_i32("hidden", hidden)?;
        let num_heads_i = to_i32("num_heads", num_heads)?;
        let num_kv_heads_i = to_i32("num_kv_heads", num_kv_heads)?;
        let head_dim_i = to_i32("head_dim", head_dim)?;
        let rotary_dim_i = to_i32("rotary_dim", geometry.rotary_dim)?;
        let position_i = to_i32("position", geometry.position)?;
        let kv_capacity_i = to_i32("kv_capacity", geometry.kv_capacity)?;
        let (mrope, sections, num_sections): (c_int, [c_int; 3], c_int) = if geometry.mrope {
            if mrope_sections.len() < 3
                || mrope_sections[..3]
                    .iter()
                    .any(|&value| value > c_int::MAX as usize)
            {
                return Err(CudaError::shape(
                    OP,
                    "M-RoPE needs at least three sections that fit i32".to_string(),
                ));
            }
            let sections = [
                mrope_sections[0] as c_int,
                mrope_sections[1] as c_int,
                mrope_sections[2] as c_int,
            ];
            if sections.iter().any(|&value| value < 0)
                || sections.iter().map(|&value| value as i64).sum::<i64>()
                    != (geometry.rotary_dim / 2) as i64
            {
                return Err(CudaError::shape(
                    OP,
                    "M-RoPE sections must be non-negative and sum to rotary_dim / 2".to_string(),
                ));
            }
            (1, sections, 3)
        } else {
            (0, [0; 3], 0)
        };
        let mut positions = [0 as c_int; 3];
        for (slot, &value) in positions.iter_mut().zip(&mrope_positions) {
            *slot = to_i32("mrope position", value)?;
        }
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.attn_decode_step)(
                input.as_ptr(),
                handles.q_proj,
                handles.k_proj,
                handles.v_proj,
                handles.o_proj,
                handles.q_norm,
                handles.k_norm,
                handles.inv_freq,
                hidden_i,
                num_heads_i,
                num_kv_heads_i,
                head_dim_i,
                rotary_dim_i,
                position_i,
                kv_capacity_i,
                geometry.rms_eps,
                geometry.scale,
                mrope,
                sections.as_ptr(),
                num_sections,
                positions[0],
                positions[1],
                positions[2],
                c_int::from(geometry.fp16_kv),
                handles.cache_k,
                handles.cache_v,
                handles.proj,
                handles.query,
                handles.attended,
                handles.scores,
                handles.status,
                out.as_mut_ptr(),
                kv_slot_out.as_mut_ptr(),
                status_out.as_mut_ptr(),
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error(OP, code, &error_buffer));
        }
        Ok(())
    }

    /// Copy `bytes` bytes between two existing device buffers (cuMemcpyDtoD).
    fn device_copy(&self, dst_handle: u64, src_handle: u64, bytes: usize) -> Result<(), CudaError> {
        if dst_handle == 0 || src_handle == 0 || bytes == 0 {
            return Err(CudaError::shape(
                "device_copy",
                "handles and byte length must be nonzero".to_string(),
            ));
        }
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.device_copy)(
                dst_handle,
                src_handle,
                bytes,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("device_copy", code, &error_buffer));
        }
        Ok(())
    }

    fn rms_norm_f32(&self, input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, CudaError> {
        let n = c_int::try_from(input.len()).map_err(|_| {
            CudaError::shape("rms_norm_f32", format!("n {} exceeds i32", input.len()))
        })?;
        let mut out = vec![0.0f32; input.len()];
        let mut error_buffer = [0 as c_char; 512];
        let code = unsafe {
            (self.fns.rms_norm_f32)(
                input.as_ptr(),
                weight.as_ptr(),
                out.as_mut_ptr(),
                n,
                eps,
                error_buffer.as_mut_ptr(),
                error_buffer.len(),
            )
        };
        if code != 0 {
            return Err(Self::launch_error("rms_norm_f32", code, &error_buffer));
        }
        Ok(out)
    }
}

#[cfg(not(any(unix, windows)))]
struct CudaDynamicRuntime {
    driver_name: String,
    module_path: PathBuf,
}

#[cfg(not(any(unix, windows)))]
impl CudaDynamicRuntime {
    fn load() -> Result<Self, String> {
        Err("CUDA dynamic loader requires Unix dlopen support (BITINF_CUDA unavailable on this platform)".to_string())
    }

    fn probe() -> Result<String, String> {
        Err("CUDA dynamic loader requires Unix dlopen support (BITINF_CUDA unavailable on this platform)".to_string())
    }

    fn unavailable(operation: &str) -> CudaError {
        CudaError::Unavailable {
            detail: format!("CUDA dynamic launch `{operation}` requires Unix dlopen support"),
        }
    }

    fn gemv_f32(
        &self,
        _matrix: &[f32],
        _rows: usize,
        _cols: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        Err(Self::unavailable("gemv_f32"))
    }

    fn matmul_f32(
        &self,
        _lhs: &[f32],
        _rows: usize,
        _inner: usize,
        _rhs: &[f32],
        _cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        Err(Self::unavailable("matmul_f32"))
    }

    fn softmax_f32(&self, _input: &[f32]) -> Result<Vec<f32>, CudaError> {
        Err(Self::unavailable("softmax_f32"))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_f32(
        &self,
        _query: &[f32],
        _key: &[f32],
        _value: &[f32],
        _queries: usize,
        _keys: usize,
        _head_dim: usize,
        _causal: bool,
        _scale: f32,
    ) -> Result<Vec<f32>, CudaError> {
        Err(Self::unavailable("attention_f32"))
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_update_device(
        &self,
        _state_handle: u64,
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _gates: &[f32],
        _betas: &[f32],
        _out: &mut [f32],
        _key_heads: usize,
        _value_heads: usize,
        _state_size: usize,
        _head_pairing: i32,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable("gdn_update_device"))
    }

    fn gdn_state_download(&self, _state_handle: u64, _state: &mut [f32]) -> Result<(), CudaError> {
        Err(Self::unavailable("gdn_state_download"))
    }

    fn gemv_f32_dual_device(
        &self,
        _handle_a: u64,
        _handle_b: u64,
        _vector: &[f32],
        _rows_a: usize,
        _rows_b: usize,
        _cols: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
        Err(Self::unavailable("gemv_f32_dual_device"))
    }

    fn gemv_f32_quad_device(
        &self,
        _handles: [u64; 4],
        _rows: [usize; 4],
        _vector: &[f32],
        _cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        Err(Self::unavailable("gemv_f32_quad_device"))
    }

    fn gemv_f32_multi_device(
        &self,
        _handle: u64,
        _vectors: &[f32],
        _tokens: usize,
        _rows: usize,
        _cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        Err(Self::unavailable("gemv_f32_multi_device"))
    }

    fn gemv_f32_quad_device_out(
        &self,
        _handles: [u64; 4],
        _rows: [usize; 4],
        _vector: &[f32],
        _cols: usize,
        _out_handle: u64,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable("gemv_f32_quad_device_out"))
    }

    fn gemv_f32_device_input(
        &self,
        _handle: u64,
        _input_handle: u64,
        _rows: usize,
        _cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        Err(Self::unavailable("gemv_f32_device_input"))
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_step_device(
        &self,
        _state_handle: u64,
        _history_handle: u64,
        _proj_handle: u64,
        _mixed_handle: u64,
        _norm_weight_handle: u64,
        _conv_weight_handle: u64,
        _out_handle: u64,
        _gates: &[f32],
        _betas: &[f32],
        _key_heads: usize,
        _value_heads: usize,
        _state_size: usize,
        _conv_kernel: usize,
        _head_pairing: i32,
        _l2_eps: f32,
        _rms_eps: f32,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable("gdn_step_device"))
    }

    fn device_download(&self, _handle: u64, _out: &mut [u8]) -> Result<(), CudaError> {
        Err(Self::unavailable("device_download"))
    }

    fn device_upload(&self, _handle: u64, _data: &[u8]) -> Result<(), CudaError> {
        Err(Self::unavailable("device_upload"))
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_read_f32(
        &self,
        _residual: &[f32],
        _norm_weight_handle: u64,
        _down_handle: u64,
        _up_handle: u64,
        _inject_handle: u64,
        _out: &mut [f32],
        _num_streams: usize,
        _hidden_size: usize,
        _low_rank: usize,
        _rms_eps: f32,
        _bf16_activations: bool,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable("hc_read_f32"))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route_device(
        &self,
        _input: &[f32],
        _input_handle: u64,
        _router_handle: u64,
        _router_rows: usize,
        _shared_gate_handle: u64,
        _shared_up_handle: u64,
        _shared_rows: usize,
        _out_handle: u64,
        _logits_out: &mut [f32],
        _hidden: usize,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable("moe_route_device"))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_step_device(
        &self,
        _input_handle: u64,
        _proj_handle: u64,
        _gate_handles: &[u64],
        _up_handles: &[u64],
        _down_handles: &[u64],
        _weights: &[f32],
        _hidden: usize,
        _intermediate: usize,
        _router_rows: usize,
        _gu: MoeExpertGeometry,
        _down: MoeExpertGeometry,
        _shared_down_handle: u64,
        _shared_scale: Option<f32>,
        _buffers: MoeStepBuffers,
        _out: &mut [f32],
    ) -> Result<(), CudaError> {
        Err(Self::unavailable("moe_step_device"))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_topk_device(
        &self,
        _logits_handle: u64,
        _num_experts: usize,
        _top_k: usize,
        _normalize_top_k_weights: bool,
        _expert_weight_scale: f32,
        _handle_table_handle: u64,
        _ids_out: &mut [i32],
        _weights_out: &mut [f32],
    ) -> Result<u32, CudaError> {
        Err(Self::unavailable("moe_topk_device"))
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_step_device_indirect(
        &self,
        _input: &[f32],
        _input_handle: u64,
        _router_handle: u64,
        _router_rows: usize,
        _shared_gate_handle: u64,
        _shared_up_handle: u64,
        _shared_rows: usize,
        _proj_handle: u64,
        _top_k: usize,
        _normalize_top_k_weights: bool,
        _expert_weight_scale: f32,
        _hidden: usize,
        _intermediate: usize,
        _gu: MoeExpertGeometry,
        _down: MoeExpertGeometry,
        _shared_down_handle: u64,
        _shared_scale: Option<f32>,
        _indirect: MoeIndirectBuffers,
        _buffers: MoeStepBuffers,
        _out: &mut [f32],
        _ids_out: &mut [i32],
        _weights_out: &mut [f32],
    ) -> Result<u32, CudaError> {
        Err(Self::unavailable("moe_step_device_indirect"))
    }

    fn attn_decode_step(&self, _step: AttnDecodeStep<'_>) -> Result<(), CudaError> {
        Err(Self::unavailable("attn_decode_step"))
    }

    fn device_copy(
        &self,
        _dst_handle: u64,
        _src_handle: u64,
        _bytes: usize,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable("device_copy"))
    }

    fn rms_norm_f32(
        &self,
        _input: &[f32],
        _weight: &[f32],
        _eps: f32,
    ) -> Result<Vec<f32>, CudaError> {
        Err(Self::unavailable("rms_norm_f32"))
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_update(
        &self,
        _state: &mut [f32],
        _q: &[f32],
        _k: &[f32],
        _v: &[f32],
        _gates: &[f32],
        _betas: &[f32],
        _out: &mut [f32],
        _key_heads: usize,
        _value_heads: usize,
        _state_size: usize,
        _head_pairing: i32,
    ) -> Result<(), CudaError> {
        Err(Self::unavailable("gdn_update"))
    }
}

/// Probe compile-time feature state, `BITINF_CUDA`, `nvcc`, `nvidia-smi`,
/// and dynamic-loader prerequisites (libcuda/launcher/module paths).
///
/// On hosts without a CUDA toolchain the probe completes successfully with
/// `toolchain` / `driver` set to `None` and `execution_available == false`;
/// tool failures are reported in `detail` rather than panicking.
pub fn probe_cuda() -> CudaProbe {
    let compile_feature = CUDA_FEATURE_ENABLED;
    let policy = cuda_policy();
    let toolchain = find_nvcc();
    let driver = find_cuda_driver();
    let toolchain_ready = policy == AcceleratorPolicy::Auto
        && compile_feature
        && toolchain.is_some()
        && driver.is_some();
    let dynamic_probe = if policy == AcceleratorPolicy::Auto {
        CudaDynamicRuntime::probe()
    } else {
        Err("CUDA disabled by BITINF_CUDA".to_string())
    };
    let execution_available = policy == AcceleratorPolicy::Auto && dynamic_probe.is_ok();
    let detail = if policy == AcceleratorPolicy::Disabled {
        "CUDA disabled by BITINF_CUDA".to_string()
    } else if let Ok(summary) = &dynamic_probe {
        format!("CUDA dynamic loader ready: {summary}")
    } else {
        format!(
            "CUDA dynamic loader unavailable: {} (nvcc found: {}, nvidia-smi found: {})",
            dynamic_probe
                .as_ref()
                .err()
                .map(String::as_str)
                .unwrap_or("unknown"),
            toolchain.is_some(),
            driver.is_some()
        )
    };
    CudaProbe {
        compile_feature,
        policy,
        toolchain,
        driver,
        toolchain_ready,
        execution_available,
        detail,
    }
}

/// An open CUDA device handle backed by the dynamic driver/module launcher.
#[derive(Clone)]
pub struct CudaDevice {
    name: String,
    driver_tool: String,
    runtime: Rc<CudaDynamicRuntime>,
}

impl fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaDevice")
            .field("name", &self.name)
            .field("driver_tool", &self.driver_tool)
            .finish()
    }
}

impl CudaDevice {
    /// Device name reported by the probe/module.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Driver/launcher tool that reported the device.
    pub fn driver_tool(&self) -> &str {
        &self.driver_tool
    }

    /// Upload one raw quantized expert matrix to CUDA memory.
    pub fn upload_raw(&self, data: &[u8]) -> Result<u64, CudaError> {
        self.runtime.upload_raw(data)
    }

    /// Release a raw quantized matrix previously uploaded by [`Self::upload_raw`].
    pub fn free_raw(&self, handle: u64) -> Result<(), CudaError> {
        self.runtime.free_raw(handle)
    }

    /// Run F32 GEMV against a dense matrix already resident on the device.
    pub fn gemv_f32_device(
        &self,
        handle: u64,
        vector: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        self.runtime.gemv_f32_device(handle, vector, rows, cols)
    }

    /// Update GDN recurrent state and produce head outputs on the CUDA device.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_update(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gates: &[f32],
        betas: &[f32],
        out: &mut [f32],
        key_heads: usize,
        value_heads: usize,
        state_size: usize,
        head_pairing: i32,
    ) -> Result<(), CudaError> {
        self.runtime.gdn_update(
            state,
            q,
            k,
            v,
            gates,
            betas,
            out,
            key_heads,
            value_heads,
            state_size,
            head_pairing,
        )
    }

    /// Run gate/up/SiLU/down for several experts in one CUDA launch.
    #[allow(clippy::too_many_arguments)]
    pub fn expert_fused_batch(
        &self,
        gate_handles: &[u64],
        up_handles: &[u64],
        down_handles: &[u64],
        input: &[f32],
        hidden: usize,
        intermediate: usize,
        gu_dtype: i32,
        gu_block_bytes: usize,
        gu_block_elements: usize,
        down_dtype: i32,
        down_block_bytes: usize,
        down_block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        self.runtime.expert_fused_batch(
            gate_handles,
            up_handles,
            down_handles,
            input,
            hidden,
            intermediate,
            gu_dtype,
            gu_block_bytes,
            gu_block_elements,
            down_dtype,
            down_block_bytes,
            down_block_elements,
        )
    }

    /// Run grouped routed experts: one group per unique expert, each group
    /// covering `group_offsets[g]..group_offsets[g + 1]` selections.
    #[allow(clippy::too_many_arguments)]
    pub fn expert_grouped_batch(
        &self,
        gate_handles: &[u64],
        up_handles: &[u64],
        down_handles: &[u64],
        group_offsets: &[i32],
        selection_rows: &[i32],
        input: &[f32],
        tokens: usize,
        hidden: usize,
        intermediate: usize,
        gu_dtype: i32,
        gu_block_bytes: usize,
        gu_block_elements: usize,
        down_dtype: i32,
        down_block_bytes: usize,
        down_block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        self.runtime.expert_grouped_batch(
            gate_handles,
            up_handles,
            down_handles,
            group_offsets,
            selection_rows,
            input,
            tokens,
            hidden,
            intermediate,
            gu_dtype,
            gu_block_bytes,
            gu_block_elements,
            down_dtype,
            down_block_bytes,
            down_block_elements,
        )
    }

    /// Run quantized GEMV against a raw matrix already resident on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_quant_raw_device(
        &self,
        handle: u64,
        input: &[f32],
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        block_bytes: usize,
        dtype: i32,
        block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        self.runtime.gemv_quant_raw_device(
            handle,
            input,
            rows,
            cols,
            blocks_per_row,
            block_bytes,
            dtype,
            block_elements,
        )
    }

    /// Quantized raw-weight GEMV on the CUDA device.
    pub fn gemv_quant_raw(
        &self,
        raw: &[u8],
        input: &[f32],
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        block_bytes: usize,
        dtype: i32,
        block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        self.runtime.gemv_quant_raw(
            raw,
            input,
            rows,
            cols,
            blocks_per_row,
            block_bytes,
            dtype,
            block_elements,
        )
    }

    fn gemv_f32(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemv(matrix, rows, cols, vector)?;
        self.runtime.gemv_f32(matrix, rows, cols, vector)
    }

    fn matmul_f32(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        rhs: &[f32],
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        validate_matmul(lhs, rows, inner, rhs, cols)?;
        self.runtime.matmul_f32(lhs, rows, inner, rhs, cols)
    }

    fn softmax_f32(&self, input: &[f32]) -> Result<Vec<f32>, CudaError> {
        validate_softmax(input)?;
        self.runtime.softmax_f32(input)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_f32(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        queries: usize,
        keys: usize,
        head_dim: usize,
        causal: bool,
        scale: f32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_attention(query, key, value, queries, keys, head_dim, causal, scale)?;
        self.runtime
            .attention_f32(query, key, value, queries, keys, head_dim, causal, scale)
    }

    fn rms_norm_f32(&self, input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, CudaError> {
        validate_rms_norm(input, weight, eps)?;
        self.runtime.rms_norm_f32(input, weight, eps)
    }
}

/// Open the CUDA device through the dynamic driver/module launcher.
///
/// Returns [`CudaError::Unavailable`] with the discovery/loading explanation
/// when `BITINF_CUDA` disables CUDA, libcuda is absent, or the launcher/module
/// image cannot be opened. On the macOS development host this is always `Err`.
pub fn open_cuda_device() -> Result<CudaDevice, CudaError> {
    if cuda_policy() == AcceleratorPolicy::Disabled {
        return Err(CudaError::Unavailable {
            detail: "CUDA disabled by BITINF_CUDA".to_string(),
        });
    }
    let runtime = CudaDynamicRuntime::load().map_err(|detail| CudaError::Unavailable {
        detail: format!("CUDA dynamic loader unavailable: {detail}"),
    })?;
    let name = match find_cuda_driver() {
        Some(driver) => format!("{} via {}", driver.summary, runtime.module_path.display()),
        None => format!("CUDA device via {}", runtime.module_path.display()),
    };
    let driver_tool = format!("libcuda ({})", runtime.driver_name);
    Ok(CudaDevice {
        name,
        driver_tool,
        runtime: Rc::new(runtime),
    })
}

/// Which compute unit a [`CudaBackend`] call used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaUnit {
    /// The operation ran on the CUDA device.
    Cuda { device: String },
    /// The operation ran on the scalar CPU fallback.
    CpuFallback { reason: String },
}

impl CudaUnit {
    /// Whether this unit is a CUDA device.
    pub fn is_cuda(&self) -> bool {
        matches!(self, Self::Cuda { .. })
    }
}

/// Result of a CUDA `*_with_fallback` call.
#[derive(Debug, Clone, PartialEq)]
pub struct FallbackResult<T> {
    pub value: T,
    pub unit: CudaUnit,
}

/// CUDA backend with scalar CPU fallback.
///
/// [`CudaBackend::open`] uses [`open_cuda_device`]; when that returns a typed
/// unavailable error, the message is recorded and every operation runs the
/// scalar CPU implementation. Direct operations on an open device call the
/// dynamic C ABI launcher (libcuda + compiled module image); `*_with_fallback`
/// methods retry on the CPU if a launch fails and report the unit used.
#[derive(Debug, Clone)]
pub struct CudaBackend {
    device: Option<CudaDevice>,
    fallback_reason: String,
}

// CudaBackend owns the dynamic CUDA runtime handle. Qwen4 expert workers share
// one backend through `Arc<Mutex<CudaBackend>>`; no cloned backend is sent
// across threads. Serializing access in the mutex keeps the Rc-based runtime
// single-threaded from the Rust aliasing perspective.
unsafe impl Send for CudaBackend {}

/// Global CUDA backend used lazily by dense `Linear` operations when CUDA is
/// available. Protected by a mutex so the Rc-based dynamic runtime is never
/// accessed concurrently.
pub fn global_gpu_backend() -> Option<&'static Mutex<CudaBackend>> {
    static BACKEND: OnceLock<Option<Mutex<CudaBackend>>> = OnceLock::new();
    BACKEND
        .get_or_init(|| {
            let backend = CudaBackend::open();
            if backend.is_accelerated() {
                Some(Mutex::new(backend))
            } else {
                None
            }
        })
        .as_ref()
}

impl CudaBackend {
    /// Probe CUDA and select the device or the CPU fallback.
    pub fn open() -> Self {
        match open_cuda_device() {
            Ok(device) => Self {
                device: Some(device),
                fallback_reason: String::new(),
            },
            Err(error) => Self {
                device: None,
                fallback_reason: error.to_string(),
            },
        }
    }

    /// Build an explicitly CPU-only backend with a caller-provided reason.
    pub fn cpu(reason: impl Into<String>) -> Self {
        Self {
            device: None,
            fallback_reason: reason.into(),
        }
    }

    /// The unit direct operations use.
    pub fn unit(&self) -> CudaUnit {
        match &self.device {
            Some(device) => CudaUnit::Cuda {
                device: device.name.clone(),
            },
            None => CudaUnit::CpuFallback {
                reason: self.fallback_reason.clone(),
            },
        }
    }

    /// Whether a CUDA device is open.
    pub fn is_accelerated(&self) -> bool {
        self.device.is_some()
    }

    /// The open CUDA device, when one exists.
    pub fn device(&self) -> Option<&CudaDevice> {
        self.device.as_ref()
    }

    /// Why this backend is on the CPU, when it is.
    pub fn fallback_reason(&self) -> Option<&str> {
        if self.device.is_none() {
            Some(&self.fallback_reason)
        } else {
            None
        }
    }

    /// Run F32 GEMV against a dense matrix already resident on the device.
    pub fn gemv_f32_device(
        &self,
        handle: u64,
        vector: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        match self.device.as_ref() {
            Some(device) => device.gemv_f32_device(handle, vector, rows, cols),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Update GDN recurrent state and produce head outputs on the CUDA device.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_f32_dual_device(
        &self,
        handle_a: u64,
        handle_b: u64,
        vector: &[f32],
        rows_a: usize,
        rows_b: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
        match self.device.as_ref() {
            Some(device) => device
                .runtime
                .gemv_f32_dual_device(handle_a, handle_b, vector, rows_a, rows_b, cols),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Run two to four dense-matrix GEMVs sharing one input vector in one
    /// kernel launch. Outputs are concatenated in matrix order.
    pub fn gemv_f32_quad_device(
        &self,
        handles: [u64; 4],
        rows: [usize; 4],
        vector: &[f32],
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        match self.device.as_ref() {
            Some(device) => device
                .runtime
                .gemv_f32_quad_device(handles, rows, vector, cols),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    pub fn gemv_f32_multi_device(
        &self,
        handle: u64,
        vectors: &[f32],
        tokens: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        match self.device.as_ref() {
            Some(device) => device
                .runtime
                .gemv_f32_multi_device(handle, vectors, tokens, rows, cols),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Run a dense-matrix GEMV chain step whose concatenated output stays in
    /// the device buffer `out_handle` (no synchronize, no D2H).
    pub fn gemv_f32_quad_device_out(
        &self,
        handles: [u64; 4],
        rows: [usize; 4],
        vector: &[f32],
        cols: usize,
        out_handle: u64,
    ) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device
                .runtime
                .gemv_f32_quad_device_out(handles, rows, vector, cols, out_handle),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Run a dense-matrix GEMV whose input vector is already on the device and
    /// return the host output after one synchronize.
    pub fn gemv_f32_device_input(
        &self,
        handle: u64,
        input_handle: u64,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        match self.device.as_ref() {
            Some(device) => device
                .runtime
                .gemv_f32_device_input(handle, input_handle, rows, cols),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Run one fused single-token attention decode step (QKV device GEMV,
    /// QK RMSNorm + RoPE/M-RoPE + optional fp16 rounding + KV append, GQA
    /// decode attention + sigmoid query gate, o_proj device-input GEMV).
    /// One synchronize inside; see [`AttnDecodeStep`].
    pub fn attn_decode_step(&self, step: AttnDecodeStep<'_>) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.attn_decode_step(step),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Copy bytes between two existing device buffers (cuMemcpyDtoD, no
    /// synchronize; ordered on the legacy default stream).
    pub fn device_copy(
        &self,
        dst_handle: u64,
        src_handle: u64,
        bytes: usize,
    ) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.device_copy(dst_handle, src_handle, bytes),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Launch the device-resident GDN decode step (conv + L2norm, recurrence +
    /// gated RMSNorm). No synchronize or host copy happens in this call.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_step_device(
        &self,
        state_handle: u64,
        history_handle: u64,
        proj_handle: u64,
        mixed_handle: u64,
        norm_weight_handle: u64,
        conv_weight_handle: u64,
        out_handle: u64,
        gates: &[f32],
        betas: &[f32],
        key_heads: usize,
        value_heads: usize,
        state_size: usize,
        conv_kernel: usize,
        head_pairing: i32,
        l2_eps: f32,
        rms_eps: f32,
    ) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.gdn_step_device(
                state_handle,
                history_handle,
                proj_handle,
                mixed_handle,
                norm_weight_handle,
                conv_weight_handle,
                out_handle,
                gates,
                betas,
                key_heads,
                value_heads,
                state_size,
                conv_kernel,
                head_pairing,
                l2_eps,
                rms_eps,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Synchronize once and copy a device buffer back to host bytes.
    pub fn device_download(&self, handle: u64, out: &mut [u8]) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.device_download(handle, out),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Copy host bytes into an existing device buffer (no allocation).
    pub fn device_upload(&self, handle: u64, data: &[u8]) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.device_upload(handle, data),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Run the fused hyper-connection read chain (grouped RMSNorm, down + SiLU,
    /// inject and up + gate + stream mean) on the device. `inject_handle == 0`
    /// selects the inject-free final mixer; `out` receives `[mixed | inject]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_read_f32(
        &self,
        residual: &[f32],
        norm_weight_handle: u64,
        down_handle: u64,
        up_handle: u64,
        inject_handle: u64,
        out: &mut [f32],
        num_streams: usize,
        hidden_size: usize,
        low_rank: usize,
        rms_eps: f32,
        bf16_activations: bool,
    ) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.hc_read_f32(
                residual,
                norm_weight_handle,
                down_handle,
                up_handle,
                inject_handle,
                out,
                num_streams,
                hidden_size,
                low_rank,
                rms_eps,
                bf16_activations,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Single-token MoE device chain, step 1 (route + shared gate/up): upload
    /// the input into `input_handle`, run the quad GEMV into `out_handle`, and
    /// copy only the router rows back after one synchronize.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_device(
        &self,
        input: &[f32],
        input_handle: u64,
        router_handle: u64,
        router_rows: usize,
        shared_gate_handle: u64,
        shared_up_handle: u64,
        shared_rows: usize,
        out_handle: u64,
        logits_out: &mut [f32],
        hidden: usize,
    ) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.moe_route_device(
                input,
                input_handle,
                router_handle,
                router_rows,
                shared_gate_handle,
                shared_up_handle,
                shared_rows,
                out_handle,
                logits_out,
                hidden,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Single-token MoE device chain, step 2 (routed experts + shared act/down
    /// + combine): one synchronize and one D2H of the combined output.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_step_device(
        &self,
        input_handle: u64,
        proj_handle: u64,
        gate_handles: &[u64],
        up_handles: &[u64],
        down_handles: &[u64],
        weights: &[f32],
        hidden: usize,
        intermediate: usize,
        router_rows: usize,
        gu: MoeExpertGeometry,
        down: MoeExpertGeometry,
        shared_down_handle: u64,
        shared_scale: Option<f32>,
        buffers: MoeStepBuffers,
        out: &mut [f32],
    ) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.moe_step_device(
                input_handle,
                proj_handle,
                gate_handles,
                up_handles,
                down_handles,
                weights,
                hidden,
                intermediate,
                router_rows,
                gu,
                down,
                shared_down_handle,
                shared_scale,
                buffers,
                out,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Device top-k + weight kernel over `logits_handle` (diagnostic/test
    /// entry point; returns status 0 ok / 1 missing resident handle / 2
    /// non-finite logits).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk_device(
        &self,
        logits_handle: u64,
        num_experts: usize,
        top_k: usize,
        normalize_top_k_weights: bool,
        expert_weight_scale: f32,
        handle_table_handle: u64,
        ids_out: &mut [i32],
        weights_out: &mut [f32],
    ) -> Result<u32, CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.moe_topk_device(
                logits_handle,
                num_experts,
                top_k,
                normalize_top_k_weights,
                expert_weight_scale,
                handle_table_handle,
                ids_out,
                weights_out,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Fully device-resident single-token MoE step (device top-k + weights,
    /// indirect expert handles, one synchronize). Returns the status word.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_step_device_indirect(
        &self,
        input: &[f32],
        input_handle: u64,
        router_handle: u64,
        router_rows: usize,
        shared_gate_handle: u64,
        shared_up_handle: u64,
        shared_rows: usize,
        proj_handle: u64,
        top_k: usize,
        normalize_top_k_weights: bool,
        expert_weight_scale: f32,
        hidden: usize,
        intermediate: usize,
        gu: MoeExpertGeometry,
        down: MoeExpertGeometry,
        shared_down_handle: u64,
        shared_scale: Option<f32>,
        indirect: MoeIndirectBuffers,
        buffers: MoeStepBuffers,
        out: &mut [f32],
        ids_out: &mut [i32],
        weights_out: &mut [f32],
    ) -> Result<u32, CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.moe_step_device_indirect(
                input,
                input_handle,
                router_handle,
                router_rows,
                shared_gate_handle,
                shared_up_handle,
                shared_rows,
                proj_handle,
                top_k,
                normalize_top_k_weights,
                expert_weight_scale,
                hidden,
                intermediate,
                gu,
                down,
                shared_down_handle,
                shared_scale,
                indirect,
                buffers,
                out,
                ids_out,
                weights_out,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    pub fn gdn_update_device(
        &self,
        state_handle: u64,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gates: &[f32],
        betas: &[f32],
        out: &mut [f32],
        key_heads: usize,
        value_heads: usize,
        state_size: usize,
        head_pairing: i32,
    ) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.gdn_update_device(
                state_handle,
                q,
                k,
                v,
                gates,
                betas,
                out,
                key_heads,
                value_heads,
                state_size,
                head_pairing,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    pub fn gdn_state_download(
        &self,
        state_handle: u64,
        state: &mut [f32],
    ) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.runtime.gdn_state_download(state_handle, state),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    pub fn gdn_update(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gates: &[f32],
        betas: &[f32],
        out: &mut [f32],
        key_heads: usize,
        value_heads: usize,
        state_size: usize,
        head_pairing: i32,
    ) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.gdn_update(
                state,
                q,
                k,
                v,
                gates,
                betas,
                out,
                key_heads,
                value_heads,
                state_size,
                head_pairing,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Run gate/up/SiLU/down for several experts in one CUDA launch.
    #[allow(clippy::too_many_arguments)]
    pub fn expert_fused_batch(
        &self,
        gate_handles: &[u64],
        up_handles: &[u64],
        down_handles: &[u64],
        input: &[f32],
        hidden: usize,
        intermediate: usize,
        gu_dtype: i32,
        gu_block_bytes: usize,
        gu_block_elements: usize,
        down_dtype: i32,
        down_block_bytes: usize,
        down_block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        match self.device.as_ref() {
            Some(device) => device.expert_fused_batch(
                gate_handles,
                up_handles,
                down_handles,
                input,
                hidden,
                intermediate,
                gu_dtype,
                gu_block_bytes,
                gu_block_elements,
                down_dtype,
                down_block_bytes,
                down_block_elements,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Run grouped routed experts: one group per unique expert, each group
    /// covering `group_offsets[g]..group_offsets[g + 1]` selections.
    #[allow(clippy::too_many_arguments)]
    pub fn expert_grouped_batch(
        &self,
        gate_handles: &[u64],
        up_handles: &[u64],
        down_handles: &[u64],
        group_offsets: &[i32],
        selection_rows: &[i32],
        input: &[f32],
        tokens: usize,
        hidden: usize,
        intermediate: usize,
        gu_dtype: i32,
        gu_block_bytes: usize,
        gu_block_elements: usize,
        down_dtype: i32,
        down_block_bytes: usize,
        down_block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        match self.device.as_ref() {
            Some(device) => device.expert_grouped_batch(
                gate_handles,
                up_handles,
                down_handles,
                group_offsets,
                selection_rows,
                input,
                tokens,
                hidden,
                intermediate,
                gu_dtype,
                gu_block_bytes,
                gu_block_elements,
                down_dtype,
                down_block_bytes,
                down_block_elements,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Upload raw quantized expert data to CUDA memory.
    pub fn upload_raw(&self, data: &[u8]) -> Result<u64, CudaError> {
        match self.device.as_ref() {
            Some(device) => device.upload_raw(data),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Release a raw expert buffer from CUDA memory.
    pub fn free_raw(&self, handle: u64) -> Result<(), CudaError> {
        match self.device.as_ref() {
            Some(device) => device.free_raw(handle),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Run quantized GEMV from a CUDA-resident raw expert buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_quant_raw_device(
        &self,
        handle: u64,
        input: &[f32],
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        block_bytes: usize,
        dtype: i32,
        block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        match self.device.as_ref() {
            Some(device) => device.gemv_quant_raw_device(
                handle,
                input,
                rows,
                cols,
                blocks_per_row,
                block_bytes,
                dtype,
                block_elements,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// Quantized raw-weight GEMV; returns `Unavailable` when no CUDA device is open.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_quant_raw(
        &self,
        raw: &[u8],
        input: &[f32],
        rows: usize,
        cols: usize,
        blocks_per_row: usize,
        block_bytes: usize,
        dtype: i32,
        block_elements: usize,
    ) -> Result<Vec<f32>, CudaError> {
        match self.device.as_ref() {
            Some(device) => device.gemv_quant_raw(
                raw,
                input,
                rows,
                cols,
                blocks_per_row,
                block_bytes,
                dtype,
                block_elements,
            ),
            None => Err(CudaError::Unavailable {
                detail: format!("CUDA CPU fallback: {}", self.fallback_reason),
            }),
        }
    }

    /// F32 GEMV (`matrix` row-major `rows x cols`, `vector.len() == cols`).
    pub fn gemv_f32(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemv(matrix, rows, cols, vector)?;
        match &self.device {
            Some(device) => device.gemv_f32(matrix, rows, cols, vector),
            None => Ok(cpu::gemv_f32(matrix, rows, cols, vector)),
        }
    }

    /// F32 matmul (`lhs` `rows x inner`, `rhs` `inner x cols`).
    pub fn matmul_f32(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        rhs: &[f32],
        cols: usize,
    ) -> Result<Vec<f32>, CudaError> {
        validate_matmul(lhs, rows, inner, rhs, cols)?;
        match &self.device {
            Some(device) => device.matmul_f32(lhs, rows, inner, rhs, cols),
            None => Ok(cpu::matmul_f32(lhs, rows, inner, rhs, cols)),
        }
    }

    /// Numerically stable F32 softmax over one finite, non-empty vector.
    pub fn softmax_f32(&self, input: &[f32]) -> Result<Vec<f32>, CudaError> {
        validate_softmax(input)?;
        match &self.device {
            Some(device) => device.softmax_f32(input),
            None => Ok(cpu::softmax_f32(input)),
        }
    }

    /// Single-head scaled dot-product attention (`query` `[queries, head_dim]`,
    /// `key`/`value` `[keys, head_dim]`).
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
    ) -> Result<Vec<f32>, CudaError> {
        validate_attention(query, key, value, queries, keys, head_dim, causal, scale)?;
        match &self.device {
            Some(device) => {
                device.attention_f32(query, key, value, queries, keys, head_dim, causal, scale)
            }
            None => Ok(cpu::attention_f32(
                query, key, value, queries, keys, head_dim, causal, scale,
            )),
        }
    }

    /// RMSNorm over one finite, non-empty vector: `x * w / sqrt(mean(x^2) + eps)`.
    pub fn rms_norm_f32(
        &self,
        input: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_rms_norm(input, weight, eps)?;
        match &self.device {
            Some(device) => device.rms_norm_f32(input, weight, eps),
            None => Ok(cpu::rms_norm_f32(input, weight, eps)),
        }
    }

    fn fallback_outcome<T>(
        &self,
        device_result: Option<Result<T, CudaError>>,
        cpu: impl FnOnce() -> T,
    ) -> FallbackResult<T> {
        match (&self.device, device_result) {
            (Some(device), Some(Ok(value))) => FallbackResult {
                value,
                unit: CudaUnit::Cuda {
                    device: device.name.clone(),
                },
            },
            (Some(_), Some(Err(error))) => FallbackResult {
                value: cpu(),
                unit: CudaUnit::CpuFallback {
                    reason: error.to_string(),
                },
            },
            (None, _) => FallbackResult {
                value: cpu(),
                unit: CudaUnit::CpuFallback {
                    reason: self.fallback_reason.clone(),
                },
            },
            (Some(_), None) => unreachable!("CUDA backend must supply a device attempt"),
        }
    }

    /// F32 GEMV with CPU retry if a CUDA dispatch fails.
    pub fn gemv_f32_with_fallback(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, CudaError> {
        validate_gemv(matrix, rows, cols, vector)?;
        let device_result = self
            .device
            .as_ref()
            .map(|device| device.gemv_f32(matrix, rows, cols, vector));
        Ok(self.fallback_outcome(device_result, || cpu::gemv_f32(matrix, rows, cols, vector)))
    }

    /// F32 matmul with CPU retry if a CUDA dispatch fails.
    pub fn matmul_f32_with_fallback(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        rhs: &[f32],
        cols: usize,
    ) -> Result<FallbackResult<Vec<f32>>, CudaError> {
        validate_matmul(lhs, rows, inner, rhs, cols)?;
        let device_result = self
            .device
            .as_ref()
            .map(|device| device.matmul_f32(lhs, rows, inner, rhs, cols));
        Ok(self.fallback_outcome(device_result, || {
            cpu::matmul_f32(lhs, rows, inner, rhs, cols)
        }))
    }

    /// Softmax with CPU retry if a CUDA dispatch fails.
    pub fn softmax_f32_with_fallback(
        &self,
        input: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, CudaError> {
        validate_softmax(input)?;
        let device_result = self.device.as_ref().map(|device| device.softmax_f32(input));
        Ok(self.fallback_outcome(device_result, || cpu::softmax_f32(input)))
    }

    /// Single-head attention with CPU retry if a CUDA dispatch fails.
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
    ) -> Result<FallbackResult<Vec<f32>>, CudaError> {
        validate_attention(query, key, value, queries, keys, head_dim, causal, scale)?;
        let device_result = self.device.as_ref().map(|device| {
            device.attention_f32(query, key, value, queries, keys, head_dim, causal, scale)
        });
        Ok(self.fallback_outcome(device_result, || {
            cpu::attention_f32(query, key, value, queries, keys, head_dim, causal, scale)
        }))
    }

    /// RMSNorm with CPU retry if a CUDA dispatch fails.
    pub fn rms_norm_f32_with_fallback(
        &self,
        input: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<FallbackResult<Vec<f32>>, CudaError> {
        validate_rms_norm(input, weight, eps)?;
        let device_result = self
            .device
            .as_ref()
            .map(|device| device.rms_norm_f32(input, weight, eps));
        Ok(self.fallback_outcome(device_result, || cpu::rms_norm_f32(input, weight, eps)))
    }
}

fn checked_product(
    operation: &'static str,
    what: &str,
    left: usize,
    right: usize,
) -> Result<usize, CudaError> {
    left.checked_mul(right).ok_or_else(|| {
        CudaError::shape(
            operation,
            format!("{what} ({left} * {right}) overflows usize"),
        )
    })
}

fn ensure_i32_len(operation: &'static str, what: &str, len: usize) -> Result<(), CudaError> {
    if len > i32::MAX as usize {
        Err(CudaError::shape(
            operation,
            format!("{what} has {len} elements; kernels use 32-bit int dimensions"),
        ))
    } else {
        Ok(())
    }
}

fn reject_non_finite(
    operation: &'static str,
    label: &str,
    values: &[f32],
) -> Result<(), CudaError> {
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(CudaError::invalid(
            operation,
            format!("{label} value at index {index} is not finite"),
        ));
    }
    Ok(())
}

fn validate_gemv(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    vector: &[f32],
) -> Result<(), CudaError> {
    const OP: &str = "gemv_f32";
    if rows == 0 || cols == 0 {
        return Err(CudaError::shape(
            OP,
            format!("rows and cols must be positive, got {rows} x {cols}"),
        ));
    }
    let matrix_len = checked_product(OP, "matrix rows * cols", rows, cols)?;
    if matrix.len() != matrix_len {
        return Err(CudaError::shape(
            OP,
            format!(
                "matrix has {} elements, expected rows * cols = {matrix_len}",
                matrix.len()
            ),
        ));
    }
    if vector.len() != cols {
        return Err(CudaError::shape(
            OP,
            format!(
                "vector has {} elements, expected cols = {cols}",
                vector.len()
            ),
        ));
    }
    ensure_i32_len(OP, "rows", rows)?;
    ensure_i32_len(OP, "cols", cols)?;
    ensure_i32_len(OP, "matrix elements", matrix_len)
}

fn validate_matmul(
    lhs: &[f32],
    rows: usize,
    inner: usize,
    rhs: &[f32],
    cols: usize,
) -> Result<(), CudaError> {
    const OP: &str = "matmul_f32";
    if rows == 0 || inner == 0 || cols == 0 {
        return Err(CudaError::shape(
            OP,
            format!("matrix dimensions must be positive, got lhs {rows} x {inner}, rhs {inner} x {cols}"),
        ));
    }
    let lhs_len = checked_product(OP, "lhs rows * inner", rows, inner)?;
    let rhs_len = checked_product(OP, "rhs inner * cols", inner, cols)?;
    let out_len = checked_product(OP, "output rows * cols", rows, cols)?;
    if lhs.len() != lhs_len {
        return Err(CudaError::shape(
            OP,
            format!(
                "lhs has {} elements, expected rows * inner = {lhs_len}",
                lhs.len()
            ),
        ));
    }
    if rhs.len() != rhs_len {
        return Err(CudaError::shape(
            OP,
            format!(
                "rhs has {} elements, expected inner * cols = {rhs_len}",
                rhs.len()
            ),
        ));
    }
    ensure_i32_len(OP, "lhs rows", rows)?;
    ensure_i32_len(OP, "inner dimension", inner)?;
    ensure_i32_len(OP, "rhs cols", cols)?;
    ensure_i32_len(OP, "lhs elements", lhs_len)?;
    ensure_i32_len(OP, "rhs elements", rhs_len)?;
    ensure_i32_len(OP, "output elements", out_len)
}

fn validate_softmax(input: &[f32]) -> Result<(), CudaError> {
    const OP: &str = "softmax_f32";
    if input.is_empty() {
        return Err(CudaError::shape(OP, "input must be non-empty"));
    }
    ensure_i32_len(OP, "input", input.len())?;
    reject_non_finite(OP, "input", input)
}

#[allow(clippy::too_many_arguments)]
fn validate_attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    queries: usize,
    keys: usize,
    head_dim: usize,
    causal: bool,
    scale: f32,
) -> Result<(), CudaError> {
    const OP: &str = "attention_f32";
    if queries == 0 || keys == 0 || head_dim == 0 {
        return Err(CudaError::shape(
            OP,
            format!("queries, keys, and head_dim must be positive, got queries={queries}, keys={keys}, head_dim={head_dim}"),
        ));
    }
    if causal && queries > keys {
        return Err(CudaError::shape(
            OP,
            format!("causal attention needs queries <= keys, got {queries} > {keys}"),
        ));
    }
    let query_len = checked_product(OP, "query queries * head_dim", queries, head_dim)?;
    let key_len = checked_product(OP, "key keys * head_dim", keys, head_dim)?;
    let value_len = checked_product(OP, "value keys * head_dim", keys, head_dim)?;
    let scores_len = checked_product(OP, "scores queries * keys", queries, keys)?;
    if query.len() != query_len {
        return Err(CudaError::shape(
            OP,
            format!(
                "query has {} elements, expected queries * head_dim = {query_len}",
                query.len()
            ),
        ));
    }
    if key.len() != key_len {
        return Err(CudaError::shape(
            OP,
            format!(
                "key has {} elements, expected keys * head_dim = {key_len}",
                key.len()
            ),
        ));
    }
    if value.len() != value_len {
        return Err(CudaError::shape(
            OP,
            format!(
                "value has {} elements, expected keys * head_dim = {value_len}",
                value.len()
            ),
        ));
    }
    ensure_i32_len(OP, "queries", queries)?;
    ensure_i32_len(OP, "keys", keys)?;
    ensure_i32_len(OP, "head_dim", head_dim)?;
    ensure_i32_len(OP, "query elements", query_len)?;
    ensure_i32_len(OP, "key/value elements", key_len)?;
    ensure_i32_len(OP, "scores elements", scores_len)?;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CudaError::invalid(
            OP,
            format!("scale must be finite and positive, got {scale}"),
        ));
    }
    reject_non_finite(OP, "query", query)?;
    reject_non_finite(OP, "key", key)?;
    reject_non_finite(OP, "value", value)?;
    Ok(())
}

fn validate_rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Result<(), CudaError> {
    const OP: &str = "rms_norm_f32";
    if input.is_empty() || weight.is_empty() {
        return Err(CudaError::shape(OP, "input and weight must be non-empty"));
    }
    if input.len() != weight.len() {
        return Err(CudaError::shape(
            OP,
            format!(
                "input has {} elements, expected weight length {}",
                input.len(),
                weight.len()
            ),
        ));
    }
    ensure_i32_len(OP, "input", input.len())?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(CudaError::invalid(
            OP,
            format!("eps must be finite and positive, got {eps}"),
        ));
    }
    reject_non_finite(OP, "input", input)?;
    reject_non_finite(OP, "weight", weight)
}

/// Scalar CPU fallback and numeric reference implementations.
mod cpu {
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
        let inv_sum = 1.0f32 / sum;
        exps.into_iter().map(|value| value * inv_sum).collect()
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
            let allowed = if causal {
                (keys - queries) + q + 1
            } else {
                keys
            };
            scores.fill(0.0);
            let mut max_score = f32::NEG_INFINITY;
            for (k, score_slot) in scores.iter_mut().enumerate().take(allowed) {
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
            for score in scores.iter_mut().take(allowed) {
                let exp = (*score - max_score).exp();
                *score = exp;
                sum += exp;
            }
            let inv_sum = 1.0f32 / sum;
            for score in scores.iter_mut().take(allowed) {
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
    pub(super) fn rms_norm_f32(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let n = input.len();
        let mut sum_sq = 0.0f32;
        for &value in input {
            sum_sq += value * value;
        }
        let inv_rms = 1.0f32 / (sum_sq / n as f32 + eps).sqrt();
        input
            .iter()
            .zip(weight)
            .map(|(&value, &scale)| value * inv_rms * scale)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensors::DType;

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

    fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let tolerance = atol + rtol * expected.abs();
            assert!(
                (actual - expected).abs() <= tolerance,
                "index {index}: actual={actual} expected={expected} tolerance={tolerance}"
            );
        }
    }

    fn ref_gemv(matrix: &[f32], rows: usize, cols: usize, vector: &[f32]) -> Vec<f32> {
        (0..rows)
            .map(|row| {
                (0..cols).fold(0.0f32, |acc, col| {
                    acc + matrix[row * cols + col] * vector[col]
                })
            })
            .collect()
    }

    fn ref_matmul(lhs: &[f32], rows: usize, inner: usize, rhs: &[f32], cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                out[row * cols + col] = (0..inner).fold(0.0f32, |acc, k| {
                    acc + lhs[row * inner + k] * rhs[k * cols + col]
                });
            }
        }
        out
    }

    fn ref_softmax(input: &[f32]) -> Vec<f32> {
        let max = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = input.iter().map(|value| (value - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.into_iter().map(|value| value / sum).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_attention(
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
        for q in 0..queries {
            let allowed = if causal {
                (keys - queries) + q + 1
            } else {
                keys
            };
            let mut scores = Vec::with_capacity(allowed);
            for k in 0..allowed {
                let dot = (0..head_dim).fold(0.0f32, |acc, d| {
                    acc + query[q * head_dim + d] * key[k * head_dim + d]
                });
                scores.push(dot * scale);
            }
            let probs = ref_softmax(&scores);
            for d in 0..head_dim {
                out[q * head_dim + d] = probs.iter().enumerate().fold(0.0f32, |acc, (k, &prob)| {
                    acc + prob * value[k * head_dim + d]
                });
            }
        }
        out
    }

    fn ref_rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let sum_sq: f32 = input.iter().map(|value| value * value).sum();
        let inv_rms = 1.0f32 / (sum_sq / input.len() as f32 + eps).sqrt();
        input
            .iter()
            .zip(weight)
            .map(|(&value, &scale)| value * inv_rms * scale)
            .collect()
    }

    #[test]
    fn policy_parsing_is_case_insensitive() {
        for disabled in ["off", "0", "false", "cpu", "disable", "disabled", " OFF "] {
            assert_eq!(
                AcceleratorPolicy::parse(Some(disabled)),
                AcceleratorPolicy::Disabled,
                "{disabled:?}"
            );
        }
        for auto in ["on", "1", "true", "auto", "", "gpu"] {
            assert_eq!(
                AcceleratorPolicy::parse(Some(auto)),
                AcceleratorPolicy::Auto,
                "{auto:?}"
            );
        }
        assert_eq!(AcceleratorPolicy::parse(None), AcceleratorPolicy::Auto);
        assert_eq!(
            cuda_policy(),
            AcceleratorPolicy::parse(std::env::var("BITINF_CUDA").ok().as_deref())
        );
    }

    #[test]
    fn probe_and_open_device_report_typed_unavailable() {
        let probe = probe_cuda();
        println!("cuda probe: {probe:?}");
        assert_eq!(probe.compile_feature, CUDA_FEATURE_ENABLED);
        assert_eq!(
            probe.execution_available,
            probe.toolchain_ready && CUDA_DRIVER_BINDING_LINKED
        );
        assert!(!probe.execution_available);
        assert!(!probe.detail.is_empty());
        let error = open_cuda_device().expect_err("CUDA launch binding is not linked");
        assert!(matches!(error, CudaError::Unavailable { .. }));
        assert!(error.to_string().contains("CUDA"));
    }

    #[test]
    fn kernel_source_lists_core_ops() {
        assert!(CUDA_KERNEL_SOURCE.contains("#include <cuda_runtime.h>"));
        for name in CUDA_KERNEL_NAMES {
            assert!(
                CUDA_KERNEL_SOURCE.contains(&format!("extern \"C\" __global__ void {name}(")),
                "missing kernel {name}"
            );
        }
        assert_eq!(CUDA_KERNEL_NAMES.len(), 28);
        assert!(CUDA_KERNEL_SOURCE.contains("bi_gemv_f32"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_gemv_f32_dual"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_gemv_f32_quad"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_gemv_f32_multi"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_matmul_f32"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_gemv_quant_raw"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_expert_gate_up_batch"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_expert_down_batch"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_expert_gate_up_grouped"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_expert_down_grouped"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_cuda_expert_grouped_batch"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_softmax_f32"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_attention_scores_softmax_f32"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_attention_weighted_sum_f32"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_rmsnorm_f32"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_gdn_update"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_gdn_conv_l2norm"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_gdn_update_gated_norm"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_hc_read_norm"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_hc_read_down"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_hc_read_up"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_moe_shared_act"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_moe_combine"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_moe_topk_device"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_moe_combine_device"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_expert_gate_up_batch_indexed"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_expert_down_batch_indexed"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_attn_prepare_decode"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_attn_decode_f32"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_cuda_attn_decode_step"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_cuda_device_copy"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_cuda_moe_route_device"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_cuda_moe_step_device"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_cuda_moe_topk_device"));
        assert!(CUDA_KERNEL_SOURCE.contains("bi_cuda_moe_step_device_indirect"));
        for symbol in CUDA_LAUNCHER_SYMBOLS {
            assert!(
                CUDA_KERNEL_SOURCE.contains(symbol),
                "missing CUDA launcher symbol {symbol}"
            );
        }
        assert!(CUDA_KERNEL_SOURCE.contains("bi_cuda_load_module"));
        assert!(CUDA_KERNEL_SOURCE.contains("cuModuleLoadData"));
        assert!(CUDA_KERNEL_SOURCE.contains("cuLaunchKernel"));
    }

    const GROUPED_EXPERT_PARITY_DTYPES: [DType; 6] = [
        DType::IQ2_S,
        DType::IQ3_XXS,
        DType::IQ3_S,
        DType::IQ4_XS,
        DType::IQ4_NL,
        DType::Q2_0,
    ];

    /// Deterministic synthetic raw matrix bytes for any grouped-expert dtype:
    /// each block starts with a finite f16 scale (~2^-5, varying mantissa) and
    /// the remaining payload bytes are pseudo-random. The dequant kernels mask
    /// every payload byte into a lookup table index (or sign bit), so every
    /// block pattern decodes to finite values and no dtype-specific packing
    /// helper is needed.
    fn synthetic_quant_raw(dtype: DType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let block_elements = dtype.block_elements();
        let block_bytes = dtype.block_bytes();
        assert_eq!(cols % block_elements, 0, "{} columns", dtype.name());
        let blocks_per_row = cols / block_elements;
        let mut raw = vec![0u8; rows * blocks_per_row * block_bytes];
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        for block in 0..rows * blocks_per_row {
            let base = block * block_bytes;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // f16 exponent 10 (2^-5) with a varying mantissa: scales ~0.03..0.06.
            let half_bits: u16 = 0x2800 | ((state >> 32) as u16 & 0x03ff);
            raw[base..base + 2].copy_from_slice(&half_bits.to_le_bytes());
            for byte in 2..block_bytes {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                raw[base + byte] = (state >> 40) as u8;
            }
        }
        raw
    }

    /// Device parity for the grouped routed-expert kernels across every
    /// quantized expert dtype the launcher dispatches (IQ2_S, IQ3_XXS, IQ3_S,
    /// IQ4_XS, IQ4_NL, Q2_0): every selection of `bi_cuda_expert_grouped_batch`
    /// must be bit-identical to running the same token through the per-expert
    /// `bi_cuda_expert_fused_batch`, including uneven groups [1,4,1] and
    /// [2,3,1] that share experts across tokens and permute selection order.
    /// Skips when no CUDA device/launcher/module is available (the default
    /// test environment).
    #[test]
    fn grouped_expert_batch_matches_fused_batch_when_cuda_available() {
        let backend = CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping CUDA grouped-expert parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        let hidden = 256usize;
        let intermediate = 256usize;
        let tokens = 6usize;
        let expert_count = 3usize;
        let inputs: Vec<Vec<f32>> = (0..tokens)
            .map(|token| seeded(0x900 + token as u64, hidden))
            .collect();
        let flat_input: Vec<f32> = inputs.iter().flatten().copied().collect();
        // (label, [(expert, token rows), ...]) with uneven group sizes.
        let layouts: [(&str, Vec<(usize, Vec<usize>)>); 2] = [
            (
                "[1,4,1]",
                vec![(0, vec![2]), (1, vec![0, 3, 4, 5]), (2, vec![1])],
            ),
            (
                "[2,3,1]",
                vec![(2, vec![0, 4]), (0, vec![1, 5, 3]), (1, vec![2])],
            ),
        ];
        let prepared: Vec<(&str, Vec<i32>, Vec<i32>)> = layouts
            .iter()
            .map(|(label, groups)| {
                let mut offsets = vec![0i32];
                let mut rows = Vec::new();
                for (_, tokens_for_expert) in groups {
                    rows.extend(tokens_for_expert.iter().map(|&token| token as i32));
                    offsets.push(rows.len() as i32);
                }
                (*label, offsets, rows)
            })
            .collect();

        for dtype in GROUPED_EXPERT_PARITY_DTYPES {
            let dtype_id = dtype.ggml_type_id() as i32;
            let block_bytes = dtype.block_bytes();
            let block_elements = dtype.block_elements();
            let mut gate_handles = Vec::new();
            let mut up_handles = Vec::new();
            let mut down_handles = Vec::new();
            for expert in 0..expert_count {
                let gate = synthetic_quant_raw(dtype, intermediate, hidden, 0x100 + expert as u64);
                let up = synthetic_quant_raw(dtype, intermediate, hidden, 0x200 + expert as u64);
                let down = synthetic_quant_raw(dtype, hidden, intermediate, 0x300 + expert as u64);
                gate_handles.push(backend.upload_raw(&gate).expect("upload gate"));
                up_handles.push(backend.upload_raw(&up).expect("upload up"));
                down_handles.push(backend.upload_raw(&down).expect("upload down"));
            }
            for ((label, groups), (_, group_offsets, selection_rows)) in
                layouts.iter().zip(&prepared)
            {
                // Handles are indexed by group, as in the engine's grouped
                // path: group g's handles belong to that group's expert.
                let layout_gates: Vec<u64> = groups
                    .iter()
                    .map(|(expert, _)| gate_handles[*expert])
                    .collect();
                let layout_ups: Vec<u64> = groups
                    .iter()
                    .map(|(expert, _)| up_handles[*expert])
                    .collect();
                let layout_downs: Vec<u64> = groups
                    .iter()
                    .map(|(expert, _)| down_handles[*expert])
                    .collect();
                let grouped = backend
                    .expert_grouped_batch(
                        &layout_gates,
                        &layout_ups,
                        &layout_downs,
                        group_offsets,
                        selection_rows,
                        &flat_input,
                        tokens,
                        hidden,
                        intermediate,
                        dtype_id,
                        block_bytes,
                        block_elements,
                        dtype_id,
                        block_bytes,
                        block_elements,
                    )
                    .unwrap_or_else(|error| {
                        panic!(
                            "grouped expert batch {} {label} failed: {error}",
                            dtype.name()
                        )
                    });
                assert_eq!(
                    grouped.len(),
                    selection_rows.len() * hidden,
                    "grouped expert batch {} {label} output length",
                    dtype.name()
                );
                let mut exact = 0usize;
                let mut total = 0usize;
                let mut max_abs = 0.0f32;
                let mut first_mismatch: Option<(usize, usize, usize, f32, f32)> = None;
                for (selection, &token) in selection_rows.iter().enumerate() {
                    let token = token as usize;
                    let expert = groups
                        .iter()
                        .find(|(_, rows)| rows.contains(&token))
                        .map(|(expert, _)| *expert)
                        .expect("selection belongs to a group");
                    let reference = backend
                        .expert_fused_batch(
                            &[gate_handles[expert]],
                            &[up_handles[expert]],
                            &[down_handles[expert]],
                            &inputs[token],
                            hidden,
                            intermediate,
                            dtype_id,
                            block_bytes,
                            block_elements,
                            dtype_id,
                            block_bytes,
                            block_elements,
                        )
                        .unwrap_or_else(|error| {
                            panic!(
                                "fused expert batch {} {label} failed: {error}",
                                dtype.name()
                            )
                        });
                    assert_eq!(reference.len(), hidden);
                    let row = &grouped[selection * hidden..(selection + 1) * hidden];
                    for (col, (actual, expected)) in row.iter().zip(&reference).enumerate() {
                        total += 1;
                        if actual.to_bits() == expected.to_bits() {
                            exact += 1;
                        } else if first_mismatch.is_none() {
                            first_mismatch = Some((selection, token, col, *actual, *expected));
                        }
                        max_abs = max_abs.max((actual - expected).abs());
                    }
                }
                println!(
                    "grouped expert batch {} {label}: max_abs_diff={max_abs} bit-exact {exact}/{total} len={} tokens={tokens}",
                    dtype.name(),
                    grouped.len()
                );
                assert!(
                    grouped.iter().all(|value| value.is_finite()),
                    "grouped expert batch {} {label} produced a non-finite value",
                    dtype.name()
                );
                assert_eq!(
                    max_abs, 0.0,
                    "grouped expert batch {} {label}: max_abs_diff={max_abs} bit-exact {exact}/{total} first_mismatch={first_mismatch:?} (selection, token, col, grouped, fused)",
                    dtype.name()
                );
                assert_eq!(
                    exact, total,
                    "grouped expert batch {} {label}: max_abs_diff={max_abs} bit-exact {exact}/{total} first_mismatch={first_mismatch:?}",
                    dtype.name()
                );
            }
            for handle in gate_handles
                .into_iter()
                .chain(up_handles)
                .chain(down_handles)
            {
                let _ = backend.free_raw(handle);
            }
        }
    }

    #[test]
    fn backend_open_falls_back_to_cpu_and_ops_match_reference() {
        let backend = CudaBackend::open();
        assert!(!backend.is_accelerated());
        assert!(!backend.unit().is_cuda());
        assert!(backend.fallback_reason().is_some());

        let (rows, cols) = (5usize, 37usize);
        let matrix = seeded(0xc001, rows * cols);
        let vector = seeded(0xc002, cols);
        let expected = ref_gemv(&matrix, rows, cols, &vector);
        let actual = backend.gemv_f32(&matrix, rows, cols, &vector).unwrap();
        assert_close(&actual, &expected, 1e-6, 1e-6);
        let result = backend
            .gemv_f32_with_fallback(&matrix, rows, cols, &vector)
            .unwrap();
        assert!(matches!(result.unit, CudaUnit::CpuFallback { .. }));
        assert_close(&result.value, &expected, 1e-6, 1e-6);

        let (m, k, n) = (4usize, 7usize, 5usize);
        let lhs = seeded(0xc003, m * k);
        let rhs = seeded(0xc004, k * n);
        let expected = ref_matmul(&lhs, m, k, &rhs, n);
        let actual = backend.matmul_f32(&lhs, m, k, &rhs, n).unwrap();
        assert_close(&actual, &expected, 1e-6, 1e-6);
        let result = backend
            .matmul_f32_with_fallback(&lhs, m, k, &rhs, n)
            .unwrap();
        assert!(matches!(result.unit, CudaUnit::CpuFallback { .. }));
        assert_close(&result.value, &expected, 1e-6, 1e-6);

        let input = seeded(0xc005, 65);
        let expected = ref_softmax(&input);
        let actual = backend.softmax_f32(&input).unwrap();
        assert_close(&actual, &expected, 1e-6, 1e-6);
        let result = backend.softmax_f32_with_fallback(&input).unwrap();
        assert!(matches!(result.unit, CudaUnit::CpuFallback { .. }));
        assert_close(&result.value, &expected, 1e-6, 1e-6);

        let (queries, keys, head_dim) = (3usize, 5usize, 8usize);
        let query = seeded(0xc006, queries * head_dim);
        let key = seeded(0xc007, keys * head_dim);
        let value = seeded(0xc008, keys * head_dim);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        for causal in [false, true] {
            let expected =
                ref_attention(&query, &key, &value, queries, keys, head_dim, causal, scale);
            let actual = backend
                .attention_f32(&query, &key, &value, queries, keys, head_dim, causal, scale)
                .unwrap();
            assert_close(&actual, &expected, 1e-6, 1e-6);
            let result = backend
                .attention_f32_with_fallback(
                    &query, &key, &value, queries, keys, head_dim, causal, scale,
                )
                .unwrap();
            assert!(matches!(result.unit, CudaUnit::CpuFallback { .. }));
            assert_close(&result.value, &expected, 1e-6, 1e-6);
        }

        let weight = seeded(0xc009, 65);
        let eps = 1e-5f32;
        let expected = ref_rms_norm(&input, &weight, eps);
        let actual = backend.rms_norm_f32(&input, &weight, eps).unwrap();
        assert_close(&actual, &expected, 1e-6, 1e-6);
        let result = backend
            .rms_norm_f32_with_fallback(&input, &weight, eps)
            .unwrap();
        assert!(matches!(result.unit, CudaUnit::CpuFallback { .. }));
        assert_close(&result.value, &expected, 1e-6, 1e-6);
    }

    #[test]
    fn forced_cpu_backend_keeps_reason() {
        let backend = CudaBackend::cpu("forced-cpu-test");
        assert!(!backend.is_accelerated());
        assert!(backend.device().is_none());
        assert_eq!(backend.fallback_reason(), Some("forced-cpu-test"));
        assert_eq!(
            backend.unit(),
            CudaUnit::CpuFallback {
                reason: "forced-cpu-test".to_string()
            }
        );
        let result = backend.softmax_f32_with_fallback(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(
            result.unit,
            CudaUnit::CpuFallback {
                reason: "forced-cpu-test".to_string()
            }
        );
    }

    #[test]
    fn invalid_inputs_are_typed_errors() {
        let backend = CudaBackend::open();
        assert!(matches!(
            backend.gemv_f32(&[], 0, 4, &[]),
            Err(CudaError::Shape {
                operation: "gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.gemv_f32(&[0.0; 6], 2, 3, &[1.0; 2]),
            Err(CudaError::Shape {
                operation: "gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.gemv_f32(&[], usize::MAX, 2, &[]),
            Err(CudaError::Shape {
                operation: "gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.matmul_f32(&[0.0; 6], 2, 3, &[0.0; 6], 3),
            Err(CudaError::Shape {
                operation: "matmul_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.softmax_f32(&[]),
            Err(CudaError::Shape {
                operation: "softmax_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.softmax_f32(&[0.0, f32::NAN]),
            Err(CudaError::InvalidArgument {
                operation: "softmax_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_f32(&[0.0; 12], &[0.0; 4], &[0.0; 4], 3, 2, 2, true, 1.0),
            Err(CudaError::Shape {
                operation: "attention_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_f32(&[0.0; 4], &[0.0; 4], &[0.0; 4], 2, 2, 2, false, 0.0),
            Err(CudaError::InvalidArgument {
                operation: "attention_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_f32(
                &[f32::NAN, 0.0, 0.0, 0.0],
                &[0.0; 4],
                &[0.0; 4],
                2,
                2,
                2,
                false,
                1.0
            ),
            Err(CudaError::InvalidArgument {
                operation: "attention_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.rms_norm_f32(&[1.0, 2.0], &[1.0], 1e-5),
            Err(CudaError::Shape {
                operation: "rms_norm_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.rms_norm_f32(&[1.0, 2.0], &[1.0, 1.0], 0.0),
            Err(CudaError::InvalidArgument {
                operation: "rms_norm_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.rms_norm_f32(&[f32::INFINITY], &[1.0], 1e-5),
            Err(CudaError::InvalidArgument {
                operation: "rms_norm_f32",
                ..
            })
        ));
    }

    #[test]
    fn dynamic_loader_unavailable_is_typed_and_cpu_fallback_holds() {
        const { assert!(CUDA_DRIVER_BINDING_LINKED) };
        let error = open_cuda_device()
            .expect_err("CUDA dynamic loader must report no GPU/toolkit on this host");
        let detail = match error {
            CudaError::Unavailable { detail } => detail,
            other => panic!("expected CudaError::Unavailable, got {other:?}"),
        };
        assert!(detail.contains("CUDA"), "detail: {detail}");
        assert!(
            detail.contains("libcuda") || detail.contains("BITINF_CUDA"),
            "detail should mention driver discovery: {detail}"
        );
        println!("cuda dynamic loader unavailable detail: {detail}");
        let backend = CudaBackend::open();
        assert!(!backend.is_accelerated());
        let fallback = backend.softmax_f32_with_fallback(&[1.0, 2.0, 3.0]).unwrap();
        assert!(matches!(fallback.unit, CudaUnit::CpuFallback { .. }));
        assert_close(&fallback.value, &ref_softmax(&[1.0, 2.0, 3.0]), 1e-6, 1e-6);
        for symbol in CUDA_LAUNCHER_SYMBOLS {
            assert!(CUDA_KERNEL_SOURCE.contains(symbol));
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn path_discovery_prefers_env_then_candidates() {
        let chosen = choose_existing_file(
            "BITINF_TEST_PATH",
            Some("/custom/cuda_launcher.so"),
            &["fallback.so"],
            |path| path == Path::new("/custom/cuda_launcher.so"),
        )
        .unwrap();
        assert_eq!(chosen, PathBuf::from("/custom/cuda_launcher.so"));

        let error = choose_existing_file(
            "BITINF_TEST_PATH",
            Some("/missing/cuda_launcher.so"),
            &["fallback.so"],
            |path| path == Path::new("fallback.so"),
        )
        .unwrap_err();
        assert!(error.contains("BITINF_TEST_PATH=/missing/cuda_launcher.so"));
        assert!(error.contains("does not exist"));

        let fallback = choose_existing_file(
            "BITINF_TEST_PATH",
            None,
            &["first.so", "second.so"],
            |path| path == Path::new("second.so"),
        )
        .unwrap();
        assert_eq!(fallback, PathBuf::from("second.so"));
        let fallback =
            choose_existing_file("BITINF_TEST_PATH", Some("   "), &["first.so"], |path| {
                path == Path::new("first.so")
            })
            .unwrap();
        assert_eq!(fallback, PathBuf::from("first.so"));
        let missing =
            choose_existing_file("BITINF_TEST_PATH", None, &["first.so"], |_| false).unwrap_err();
        assert!(missing.contains("BITINF_TEST_PATH") && missing.contains("first.so"));
        println!("cuda path discovery test: env override / candidate fallback / missing verified");
    }

    #[test]
    fn module_image_preparation_terminates_text_ptx_only() {
        let ptx = prepare_module_image(b".version 8.0\n".to_vec(), true).unwrap();
        assert!(ptx.ends_with(&[0]));
        assert_eq!(&ptx[..ptx.len() - 1], b".version 8.0\n");
        let elf = b"\x7fELFcubin".to_vec();
        assert_eq!(prepare_module_image(elf.clone(), true).unwrap(), elf);
        assert!(prepare_module_image(Vec::new(), true).is_err());
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn missing_library_override_reports_dlopen_failure() {
        let error = match open_named_library_with_override(
            Some("__bitinf_missing_cuda_driver__"),
            &["libcuda.so.1"],
        ) {
            Ok(_) => panic!("missing library override unexpectedly opened"),
            Err(error) => error,
        };
        assert!(error.contains("__bitinf_missing_cuda_driver__"));
        assert!(
            error.contains("dlopen") || error.contains("LoadLibraryW"),
            "unexpected loader error: {error}"
        );
    }

    fn gdn_chain_lcg(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 33) as f32) / ((1u64 << 31) as f32);
                (unit * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn gdn_chain_upload(backend: &CudaBackend, data: &[f32]) -> u64 {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        backend.upload_raw(bytes).expect("upload GDN chain buffer")
    }

    fn gdn_chain_download(backend: &CudaBackend, handle: u64, out: &mut [f32]) {
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4) };
        backend
            .device_download(handle, bytes)
            .expect("download GDN chain buffer");
    }

    fn gdn_chain_matvec(weights: &[f32], rows: usize, cols: usize, input: &[f32]) -> Vec<f32> {
        (0..rows)
            .map(|row| {
                let mut acc = 0.0f32;
                for col in 0..cols {
                    acc += weights[row * cols + col] * input[col];
                }
                acc
            })
            .collect()
    }

    /// Host f32 reference for one GDN decode token: projections, conv+SiLU,
    /// L2 norm, gates, recurrence, gated RMSNorm and out_proj, in the same
    /// operation order as `GdnMixer::forward`'s CPU path.
    #[allow(clippy::too_many_arguments)]
    fn gdn_chain_host_step(
        hidden: usize,
        key_heads: usize,
        value_heads: usize,
        state_size: usize,
        conv_kernel: usize,
        head_pairing: i32,
        weights: (&[f32], &[f32], &[f32], &[f32], &[f32]),
        conv: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        state: &mut [f32],
        history: &mut [f32],
        input: &[f32],
    ) -> Vec<f32> {
        let (qkv_w, z_w, alpha_w, beta_w, out_w) = weights;
        let qk_dim = key_heads * state_size;
        let value_dim = value_heads * state_size;
        let channels = 2 * qk_dim + value_dim;
        let qkv = gdn_chain_matvec(qkv_w, channels, hidden, input);
        let z = gdn_chain_matvec(z_w, value_dim, hidden, input);
        let alpha = gdn_chain_matvec(alpha_w, value_heads, hidden, input);
        let beta_raw = gdn_chain_matvec(beta_w, value_heads, hidden, input);
        let history_rows = conv_kernel - 1;
        let mut mixed = vec![0.0f32; channels];
        for channel in 0..channels {
            let mut acc = 0.0f32;
            for tap in 0..history_rows {
                acc += history[channel * history_rows + tap] * conv[channel * conv_kernel + tap];
            }
            acc += qkv[channel] * conv[channel * conv_kernel + conv_kernel - 1];
            let sigmoid = 1.0f32 / (1.0 + (-acc).exp());
            mixed[channel] = acc * sigmoid;
            for tap in 0..history_rows - 1 {
                history[channel * history_rows + tap] = history[channel * history_rows + tap + 1];
            }
            history[channel * history_rows + history_rows - 1] = qkv[channel];
        }
        let qk_scale = 1.0f32 / (state_size as f32).sqrt();
        for head in 0..2 * key_heads {
            let base = head * state_size;
            let mut sum_sq = 0.0f32;
            for &value in &mixed[base..base + state_size] {
                sum_sq += value * value;
            }
            let inv = 1.0f32 / (sum_sq + 1e-6).sqrt();
            for value in &mut mixed[base..base + state_size] {
                *value *= inv;
                if head < key_heads {
                    *value *= qk_scale;
                }
            }
        }
        let mut gates = vec![0.0f32; value_heads];
        let mut betas = vec![0.0f32; value_heads];
        for head in 0..value_heads {
            let value = alpha[head] + dt_bias[head];
            let softplus = if value > 20.0 {
                value
            } else {
                value.exp().ln_1p()
            };
            gates[head] = ssm_a[head] * softplus;
            betas[head] = 1.0f32 / (1.0 + (-beta_raw[head]).exp());
        }
        let mut recurrent = vec![0.0f32; value_dim];
        for head in 0..value_heads {
            let source = if head_pairing == 0 {
                head / (value_heads / key_heads)
            } else {
                head % key_heads
            };
            let decay = gates[head].exp();
            let beta = betas[head];
            let head_state = head * state_size * state_size;
            for column in 0..state_size {
                let mut sk = 0.0f32;
                for row in 0..state_size {
                    let slot = head_state + row * state_size + column;
                    state[slot] *= decay;
                    sk += state[slot] * mixed[qk_dim + source * state_size + row];
                }
                let delta = (mixed[2 * qk_dim + head * state_size + column] - sk) * beta;
                let mut dot_value = 0.0f32;
                for row in 0..state_size {
                    let slot = head_state + row * state_size + column;
                    state[slot] += mixed[qk_dim + source * state_size + row] * delta;
                    dot_value += state[slot] * mixed[source * state_size + row];
                }
                recurrent[head * state_size + column] = dot_value;
            }
        }
        let mut normalized = vec![0.0f32; value_dim];
        for head in 0..value_heads {
            let base = head * state_size;
            let mut sum_sq = 0.0f32;
            for &value in &recurrent[base..base + state_size] {
                sum_sq += value * value;
            }
            let scale = 1.0f32 / (sum_sq / state_size as f32 + 1e-5).sqrt();
            for column in 0..state_size {
                let gate = 1.0f32 / (1.0 + (-z[base + column]).exp());
                normalized[base + column] = recurrent[base + column] * scale * norm[column] * gate;
            }
        }
        gdn_chain_matvec(out_w, hidden, value_dim, &normalized)
    }

    fn assert_f32_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        let mut max_difference = 0.0f32;
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let difference = (actual - expected).abs();
            max_difference = max_difference.max(difference);
            assert!(
                difference <= tolerance,
                "{label}[{index}]: got {actual}, expected {expected}, difference {difference}"
            );
        }
        println!("{label}: max |difference| = {max_difference:.3e}");
    }

    /// Device parity for the fused GDN decode chain primitives:
    /// `gemv_f32_quad_device_out` (output stays on device) ->
    /// `gdn_step_device` (conv+SiLU+L2norm, recurrence+gated RMSNorm) ->
    /// `gemv_f32_device_input` (out_proj reads the normalized device vector),
    /// including the device-resident recurrent state and conv history across
    /// three tokens. Skipped when no CUDA device/launcher/module is available.
    #[test]
    fn gdn_device_chain_matches_host_reference_when_cuda_available() {
        let backend = CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping CUDA GDN device-chain parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        const HIDDEN: usize = 32;
        const KEY_HEADS: usize = 2;
        const VALUE_HEADS: usize = 4;
        const STATE_SIZE: usize = 8;
        const CONV_KERNEL: usize = 4;
        const PAIRING: i32 = 1;
        let qk_dim = KEY_HEADS * STATE_SIZE;
        let value_dim = VALUE_HEADS * STATE_SIZE;
        let channels = 2 * qk_dim + value_dim;
        let history_rows = CONV_KERNEL - 1;
        let qkv_w = gdn_chain_lcg(channels * HIDDEN, 0x1111, 0.25);
        let z_w = gdn_chain_lcg(value_dim * HIDDEN, 0x2222, 0.25);
        let alpha_w = gdn_chain_lcg(VALUE_HEADS * HIDDEN, 0x3333, 0.25);
        let beta_w = gdn_chain_lcg(VALUE_HEADS * HIDDEN, 0x4444, 0.25);
        let out_w = gdn_chain_lcg(HIDDEN * value_dim, 0x5555, 0.25);
        let conv_w = gdn_chain_lcg(channels * CONV_KERNEL, 0x6666, 0.25);
        let ssm_a: Vec<f32> = (0..VALUE_HEADS)
            .map(|head| -0.25 - 0.05 * head as f32)
            .collect();
        let dt_bias: Vec<f32> = (0..VALUE_HEADS)
            .map(|head| 0.1 * ((head % 3) as f32 - 1.0))
            .collect();
        let norm_w: Vec<f32> = (0..STATE_SIZE)
            .map(|index| 1.0 - 0.5 * index as f32 / STATE_SIZE as f32)
            .collect();

        let qkv_h = gdn_chain_upload(&backend, &qkv_w);
        let z_h = gdn_chain_upload(&backend, &z_w);
        let out_h = gdn_chain_upload(&backend, &out_w);
        let conv_h = gdn_chain_upload(&backend, &conv_w);
        let norm_h = gdn_chain_upload(&backend, &norm_w);
        let proj_h = gdn_chain_upload(&backend, &vec![0.0f32; channels + value_dim]);
        let mixed_h = gdn_chain_upload(&backend, &vec![0.0f32; channels]);
        let normalized_h = gdn_chain_upload(&backend, &vec![0.0f32; value_dim]);
        let mut host_state = vec![0.0f32; VALUE_HEADS * STATE_SIZE * STATE_SIZE];
        let mut host_history = vec![0.0f32; channels * history_rows];
        let state_h = gdn_chain_upload(&backend, &host_state);
        let history_h = gdn_chain_upload(&backend, &host_history);

        for token in 0..3usize {
            let input = gdn_chain_lcg(HIDDEN, 0x7000 + token as u64, 1.0);
            let alpha = gdn_chain_matvec(&alpha_w, VALUE_HEADS, HIDDEN, &input);
            let beta_raw = gdn_chain_matvec(&beta_w, VALUE_HEADS, HIDDEN, &input);
            let (gates, betas): (Vec<f32>, Vec<f32>) = (0..VALUE_HEADS)
                .map(|head| {
                    let value = alpha[head] + dt_bias[head];
                    let softplus = if value > 20.0 {
                        value
                    } else {
                        value.exp().ln_1p()
                    };
                    (
                        ssm_a[head] * softplus,
                        1.0f32 / (1.0 + (-beta_raw[head]).exp()),
                    )
                })
                .unzip();
            backend
                .gemv_f32_quad_device_out(
                    [qkv_h, z_h, 0, 0],
                    [channels, value_dim, 0, 0],
                    &input,
                    HIDDEN,
                    proj_h,
                )
                .expect("device quad GEMV with device output");
            backend
                .gdn_step_device(
                    state_h,
                    history_h,
                    proj_h,
                    mixed_h,
                    norm_h,
                    conv_h,
                    normalized_h,
                    &gates,
                    &betas,
                    KEY_HEADS,
                    VALUE_HEADS,
                    STATE_SIZE,
                    CONV_KERNEL,
                    PAIRING,
                    1e-6,
                    1e-5,
                )
                .expect("device GDN step");
            let actual = backend
                .gemv_f32_device_input(out_h, normalized_h, HIDDEN, value_dim)
                .expect("device-input out_proj");
            let expected = gdn_chain_host_step(
                HIDDEN,
                KEY_HEADS,
                VALUE_HEADS,
                STATE_SIZE,
                CONV_KERNEL,
                PAIRING,
                (&qkv_w, &z_w, &alpha_w, &beta_w, &out_w),
                &conv_w,
                &ssm_a,
                &dt_bias,
                &norm_w,
                &mut host_state,
                &mut host_history,
                &input,
            );
            assert_f32_close(
                &actual,
                &expected,
                1e-4,
                &format!("GDN device chain token {token} output"),
            );
        }
        let mut device_state = vec![0.0f32; host_state.len()];
        gdn_chain_download(&backend, state_h, &mut device_state);
        assert_f32_close(
            &device_state,
            &host_state,
            1e-4,
            "GDN device chain final state",
        );
        let mut device_history = vec![0.0f32; host_history.len()];
        gdn_chain_download(&backend, history_h, &mut device_history);
        assert_f32_close(
            &device_history,
            &host_history,
            1e-4,
            "GDN device chain final conv history",
        );

        for handle in [
            qkv_h,
            z_h,
            out_h,
            conv_h,
            norm_h,
            proj_h,
            mixed_h,
            normalized_h,
            state_h,
            history_h,
        ] {
            let _ = backend.free_raw(handle);
        }
    }

    /// Port of `round_f16` (`qwen4_engine.rs`): F32 -> IEEE binary16
    /// round-to-nearest-even -> F32, used by the fp16 KV-cache reference.
    #[allow(clippy::excessive_precision)]
    fn attn_chain_round_f16(value: f32) -> f32 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32;
        let mantissa = bits & 0x007f_ffff;
        let half = if exponent == 0xff {
            if mantissa == 0 {
                sign | 0x7c00
            } else {
                let payload = (mantissa >> 13) as u16;
                sign | 0x7c00 | payload.max(1)
            }
        } else {
            let half_exponent = exponent - 127 + 15;
            if half_exponent >= 0x1f {
                sign | 0x7c00
            } else if half_exponent <= 0 {
                if half_exponent < -10 {
                    sign
                } else {
                    let mantissa = mantissa | 0x0080_0000;
                    let shift = (14 - half_exponent) as u32;
                    let mut half_mantissa = mantissa >> shift;
                    let remainder = mantissa & ((1u32 << shift) - 1);
                    let halfway = 1u32 << (shift - 1);
                    if remainder > halfway || (remainder == halfway && (half_mantissa & 1) == 1) {
                        half_mantissa += 1;
                    }
                    sign | half_mantissa as u16
                }
            } else {
                let mut half = ((half_exponent as u16) << 10) | ((mantissa >> 13) as u16);
                let remainder = mantissa & 0x1fff;
                if remainder > 0x1000 || (remainder == 0x1000 && (half & 1) == 1) {
                    half = half.wrapping_add(1);
                    if half & 0x7c00 == 0x7c00 {
                        sign | 0x7c00
                    } else {
                        sign | half
                    }
                } else {
                    sign | half
                }
            }
        };
        crate::tensors::f16_to_f32(half)
    }

    /// Host f32 reference for one single-token attention decode step in the
    /// same operation order as `prepare_qwen4_dense_attention_token` +
    /// `Attention::forward_step` + `apply_qwen4_attention_gates` + o_proj:
    /// q/k/v projections, Q/K RMSNorm, half-split RoPE or section-wise
    /// M-RoPE, optional fp16 KV rounding, KV append at `position`, GQA
    /// scores/softmax/weighted sum, sigmoid query gate and o_proj matvec.
    #[allow(clippy::too_many_arguments)]
    fn attn_chain_host_step(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        rope_base: f32,
        position: usize,
        mrope: bool,
        sections: &[usize],
        mrope_positions: [usize; 3],
        fp16_kv: bool,
        eps: f32,
        scale: f32,
        hidden: usize,
        weights: (&[f32], &[f32], &[f32], &[f32]),
        q_norm: &[f32],
        k_norm: &[f32],
        input: &[f32],
        cache_k: &mut [f32],
        cache_v: &mut [f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (q_w, k_w, v_w, o_w) = weights;
        let query_width = num_heads * head_dim;
        let kv_width = num_kv_heads * head_dim;
        let q_full = gdn_chain_matvec(q_w, 2 * query_width, hidden, input);
        let mut key = gdn_chain_matvec(k_w, kv_width, hidden, input);
        let mut value = gdn_chain_matvec(v_w, kv_width, hidden, input);
        let mut query = Vec::with_capacity(query_width);
        let mut gates = Vec::with_capacity(query_width);
        for head in 0..num_heads {
            let base = head * 2 * head_dim;
            query.extend_from_slice(&q_full[base..base + head_dim]);
            gates.extend_from_slice(&q_full[base + head_dim..base + 2 * head_dim]);
        }
        let rms = |values: &mut [f32], weight: &[f32]| {
            for head in values.chunks_exact_mut(head_dim) {
                let mut sum_sq = 0.0f32;
                for &element in head.iter() {
                    sum_sq += element * element;
                }
                let inv_rms = 1.0f32 / (sum_sq / head_dim as f32 + eps).sqrt();
                for index in 0..head_dim {
                    head[index] = head[index] * inv_rms * weight[index];
                }
            }
        };
        rms(&mut query, q_norm);
        rms(&mut key, k_norm);
        let half = rotary_dim / 2;
        let rotate = |values: &mut [f32]| {
            for head in values.chunks_exact_mut(head_dim) {
                for pair in 0..half {
                    let stream_position = if mrope {
                        if pair < sections[0] {
                            mrope_positions[0]
                        } else if pair < sections[0] + sections[1] {
                            mrope_positions[1]
                        } else {
                            mrope_positions[2]
                        }
                    } else {
                        position
                    };
                    let exponent = -2.0 * pair as f32 / rotary_dim as f32;
                    let angle = stream_position as f32 * rope_base.powf(exponent);
                    let (sin, cos) = angle.sin_cos();
                    let j = pair + half;
                    let x_i = head[pair];
                    let x_j = head[j];
                    head[pair] = x_i * cos - x_j * sin;
                    head[j] = x_i * sin + x_j * cos;
                }
            }
        };
        rotate(&mut query);
        rotate(&mut key);
        if fp16_kv {
            for element in key.iter_mut() {
                *element = attn_chain_round_f16(*element);
            }
            for element in value.iter_mut() {
                *element = attn_chain_round_f16(*element);
            }
        }
        let start = position * kv_width;
        cache_k[start..start + kv_width].copy_from_slice(&key);
        cache_v[start..start + kv_width].copy_from_slice(&value);
        let history_len = position + 1;
        let group_size = num_heads / num_kv_heads;
        let mut attended = vec![0.0f32; query_width];
        let mut logits = Vec::with_capacity(history_len);
        for head in 0..num_heads {
            let kv_head = head / group_size;
            logits.clear();
            for pos in 0..history_len {
                let k_base = pos * kv_width + kv_head * head_dim;
                let mut acc = 0.0f32;
                for d in 0..head_dim {
                    acc += query[head * head_dim + d] * cache_k[k_base + d];
                }
                logits.push(acc * scale);
            }
            let mut max = logits[0];
            for &logit in &logits[1..] {
                if logit > max {
                    max = logit;
                }
            }
            let mut sum = 0.0f32;
            let mut probabilities = Vec::with_capacity(history_len);
            for &logit in &logits {
                let e = (logit - max).exp();
                sum += e;
                probabilities.push(e);
            }
            for probability in &mut probabilities {
                *probability /= sum;
            }
            for (pos, &probability) in probabilities.iter().enumerate() {
                let v_base = pos * kv_width + kv_head * head_dim;
                for d in 0..head_dim {
                    attended[head * head_dim + d] += probability * cache_v[v_base + d];
                }
            }
        }
        for head in 0..num_heads {
            for d in 0..head_dim {
                let gate = gates[head * head_dim + d];
                attended[head * head_dim + d] *= 1.0 / (1.0 + (-gate).exp());
            }
        }
        let out = gdn_chain_matvec(o_w, hidden, query_width, &attended);
        (out, key, value)
    }

    /// Device parity for the fused single-token attention decode chain
    /// (`bi_cuda_attn_decode_step`): q/k/v quad GEMV with device output ->
    /// QK RMSNorm + RoPE / section-wise M-RoPE + optional fp16 KV rounding +
    /// KV append -> GQA decode attention + sigmoid query gate -> o_proj GEMV
    /// over the device-resident attended vector, across three tokens (history
    /// 1..3) and four geometries/modes. Skipped when no CUDA device/launcher/
    /// module is available.
    #[test]
    fn attn_decode_chain_matches_host_reference_when_cuda_available() {
        let backend = CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping CUDA attention decode-chain parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        const HIDDEN: usize = 32;
        const EPS: f32 = 1e-5;
        const ROPE_BASE: f32 = 10_000.0;
        const CAPACITY: usize = 8;
        const MR_SECTIONS: [usize; 3] = [2, 2, 0];
        let cases: [(&str, usize, usize, usize, usize, Option<&[usize]>, bool); 4] = [
            ("gqa-plain", 4, 2, 16, 8, None, false),
            ("gqa-mrope", 4, 2, 16, 8, Some(&MR_SECTIONS), false),
            ("gqa-fp16-kv", 4, 2, 16, 16, None, true),
            ("mha-small", 2, 2, 8, 8, None, false),
        ];
        for (label, num_heads, num_kv_heads, head_dim, rotary_dim, mrope_sections, fp16_kv) in cases
        {
            let query_width = num_heads * head_dim;
            let kv_width = num_kv_heads * head_dim;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let q_w = gdn_chain_lcg(2 * query_width * HIDDEN, 0x211, 0.2);
            let k_w = gdn_chain_lcg(kv_width * HIDDEN, 0x212, 0.2);
            let v_w = gdn_chain_lcg(kv_width * HIDDEN, 0x213, 0.2);
            let o_w = gdn_chain_lcg(HIDDEN * query_width, 0x214, 0.2);
            let q_norm: Vec<f32> = (0..head_dim)
                .map(|index| 1.0 + 0.2 * (index as f32 / head_dim as f32))
                .collect();
            let k_norm: Vec<f32> = (0..head_dim)
                .map(|index| 1.0 - 0.1 * (index as f32 / head_dim as f32))
                .collect();
            let inv_freq: Vec<f32> = (0..rotary_dim / 2)
                .map(|pair| ROPE_BASE.powf(-2.0 * pair as f32 / rotary_dim as f32))
                .collect();
            let q_h = gdn_chain_upload(&backend, &q_w);
            let k_h = gdn_chain_upload(&backend, &k_w);
            let v_h = gdn_chain_upload(&backend, &v_w);
            let o_h = gdn_chain_upload(&backend, &o_w);
            let q_norm_h = gdn_chain_upload(&backend, &q_norm);
            let k_norm_h = gdn_chain_upload(&backend, &k_norm);
            let inv_freq_h = gdn_chain_upload(&backend, &inv_freq);
            let proj_h = gdn_chain_upload(&backend, &vec![0.0f32; 2 * query_width + 2 * kv_width]);
            let query_h = gdn_chain_upload(&backend, &vec![0.0f32; query_width]);
            let attended_h = gdn_chain_upload(&backend, &vec![0.0f32; query_width]);
            let scores_h = gdn_chain_upload(&backend, &vec![0.0f32; num_heads * CAPACITY]);
            let status_h = backend
                .upload_raw(&vec![0u8; num_heads * std::mem::size_of::<i32>()])
                .expect("upload attention status");
            let mut cache_k = vec![0.0f32; CAPACITY * kv_width];
            let mut cache_v = vec![0.0f32; CAPACITY * kv_width];
            let cache_k_h = gdn_chain_upload(&backend, &cache_k);
            let cache_v_h = gdn_chain_upload(&backend, &cache_v);
            for token in 0..3usize {
                let position = token;
                let input = gdn_chain_lcg(HIDDEN, 0x777 + token as u64, 1.0);
                let mrope_positions = if mrope_sections.is_some() {
                    [position, position / 2 + 1, position + 2]
                } else {
                    [position; 3]
                };
                let mut out = vec![0.0f32; HIDDEN];
                let mut kv_slot = vec![0.0f32; 2 * kv_width];
                let mut status = vec![0i32; num_heads];
                backend
                    .attn_decode_step(AttnDecodeStep {
                        input: &input,
                        handles: AttnDecodeHandles {
                            q_proj: q_h,
                            k_proj: k_h,
                            v_proj: v_h,
                            o_proj: o_h,
                            q_norm: q_norm_h,
                            k_norm: k_norm_h,
                            inv_freq: inv_freq_h,
                            cache_k: cache_k_h,
                            cache_v: cache_v_h,
                            proj: proj_h,
                            query: query_h,
                            attended: attended_h,
                            scores: scores_h,
                            status: status_h,
                        },
                        geometry: AttnDecodeGeometry {
                            hidden: HIDDEN,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            rotary_dim,
                            position,
                            kv_capacity: CAPACITY,
                            rms_eps: EPS,
                            scale,
                            mrope: mrope_sections.is_some(),
                            fp16_kv,
                        },
                        mrope_sections: mrope_sections.unwrap_or(&[]),
                        mrope_positions,
                        out: &mut out,
                        kv_slot_out: &mut kv_slot,
                        status_out: &mut status,
                    })
                    .unwrap_or_else(|error| panic!("{label} token {token}: {error}"));
                assert_eq!(status, vec![0i32; num_heads], "{label}: status");
                let (expected, expected_k, expected_v) = attn_chain_host_step(
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    ROPE_BASE,
                    position,
                    mrope_sections.is_some(),
                    mrope_sections.unwrap_or(&[]),
                    mrope_positions,
                    fp16_kv,
                    EPS,
                    scale,
                    HIDDEN,
                    (&q_w, &k_w, &v_w, &o_w),
                    &q_norm,
                    &k_norm,
                    &input,
                    &mut cache_k,
                    &mut cache_v,
                );
                assert_f32_close(
                    &out,
                    &expected,
                    1e-4,
                    &format!("attention chain {label} token {token} output"),
                );
                assert_f32_close(
                    &kv_slot[..kv_width],
                    &expected_k,
                    1e-5,
                    &format!("attention chain {label} token {token} k slot"),
                );
                assert_f32_close(
                    &kv_slot[kv_width..],
                    &expected_v,
                    1e-5,
                    &format!("attention chain {label} token {token} v slot"),
                );
                let mut device_k = vec![0.0f32; CAPACITY * kv_width];
                let mut device_v = vec![0.0f32; CAPACITY * kv_width];
                gdn_chain_download(&backend, cache_k_h, &mut device_k);
                gdn_chain_download(&backend, cache_v_h, &mut device_v);
                assert_f32_close(
                    &device_k[(position * kv_width)..((position + 1) * kv_width)],
                    &expected_k,
                    1e-5,
                    &format!("attention chain {label} token {token} device k slot"),
                );
                assert_f32_close(
                    &device_v[(position * kv_width)..((position + 1) * kv_width)],
                    &expected_v,
                    1e-5,
                    &format!("attention chain {label} token {token} device v slot"),
                );
            }
            for handle in [
                q_h, k_h, v_h, o_h, q_norm_h, k_norm_h, inv_freq_h, proj_h, query_h, attended_h,
                scores_h, status_h, cache_k_h, cache_v_h,
            ] {
                let _ = backend.free_raw(handle);
            }
        }
    }

    fn hc_chain_round_bf16(value: f32) -> f32 {
        let bits = value.to_bits();
        if (bits & 0x7fff_ffff) > 0x7f80_0000 {
            return f32::from_bits((bits & 0xffff_0000) | 0x0040_0000);
        }
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        f32::from_bits(rounded & 0xffff_0000)
    }

    /// Host f32 reference for one hyper-connection read in the same operation
    /// order as `GatedResidual::read`'s scalar path.
    #[allow(clippy::too_many_arguments)]
    fn hc_chain_host_read(
        hc: usize,
        hidden: usize,
        low_rank: usize,
        rms_eps: f32,
        bf16: bool,
        residual: &[f32],
        norm: &[f32],
        down: &[f32],
        up: &[f32],
        inject: Option<&[f32]>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let hc_dim = hc * hidden;
        let mut normalized = vec![0.0f32; hc_dim];
        for stream in 0..hc {
            let base = stream * hidden;
            let mut sum_sq = 0.0f32;
            for &value in &residual[base..base + hidden] {
                sum_sq += value * value;
            }
            let scale = 1.0f32 / (sum_sq / hidden as f32 + rms_eps).sqrt();
            for index in 0..hidden {
                normalized[base + index] = residual[base + index] * scale * norm[base + index];
            }
        }
        let activation: Vec<f32> = if bf16 {
            normalized
                .iter()
                .map(|&value| hc_chain_round_bf16(value))
                .collect()
        } else {
            normalized.clone()
        };
        let down_values = gdn_chain_matvec(down, low_rank, hc_dim, &activation);
        let lo: Vec<f32> = down_values
            .iter()
            .map(|&acc| {
                let value = acc / hc as f32;
                let silu = value * (1.0f32 / (1.0f32 + (-value).exp()));
                if bf16 {
                    hc_chain_round_bf16(silu)
                } else {
                    silu
                }
            })
            .collect();
        let up_values = gdn_chain_matvec(up, hc_dim, low_rank, &lo);
        let mut mixed = vec![0.0f32; hidden];
        for stream in 0..hc {
            let base = stream * hidden;
            for index in 0..hidden {
                mixed[index] += normalized[base + index]
                    * (1.0f32 / (1.0f32 + (-up_values[base + index]).exp()));
            }
        }
        for value in &mut mixed {
            *value /= hc as f32;
        }
        let inject_values =
            inject.map(|weights| gdn_chain_matvec(weights, hc, hc_dim, &activation));
        (mixed, inject_values)
    }

    /// Device parity for the fused hyper-connection read chain
    /// (`bi_cuda_hc_read_f32`: grouped RMSNorm, down + SiLU, inject, up + gate +
    /// stream mean) against the host f32 reference, with and without BF16
    /// activations and with/without the inject projection. Skipped when no CUDA
    /// device/launcher/module is available.
    #[test]
    fn hc_read_device_chain_matches_host_reference_when_cuda_available() {
        let backend = CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping CUDA HC device-chain parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        const HC: usize = 4;
        const HIDDEN: usize = 320;
        const LOW_RANK: usize = 48;
        const RMS_EPS: f32 = 1e-5;
        let hc_dim = HC * HIDDEN;
        let norm: Vec<f32> = (0..hc_dim)
            .map(|index| 1.0 - 0.6 * index as f32 / hc_dim as f32)
            .collect();
        let down = gdn_chain_lcg(LOW_RANK * hc_dim, 0x1111_2222, 0.1);
        let up = gdn_chain_lcg(hc_dim * LOW_RANK, 0x3333_4444, 0.1);
        let inject = gdn_chain_lcg(HC * hc_dim, 0x5555_6666, 0.1);
        let norm_h = gdn_chain_upload(&backend, &norm);
        let down_h = gdn_chain_upload(&backend, &down);
        let up_h = gdn_chain_upload(&backend, &up);
        let inject_h = gdn_chain_upload(&backend, &inject);
        let mut weights = vec![norm_h, down_h, up_h, inject_h];
        for pass in 0..4usize {
            let bf16 = pass % 2 == 1;
            let has_inject = pass < 2;
            let residual = gdn_chain_lcg(hc_dim, 0x7000 + pass as u64, 0.75);
            let mut out = vec![0.0f32; HIDDEN + if has_inject { HC } else { 0 }];
            backend
                .hc_read_f32(
                    &residual,
                    norm_h,
                    down_h,
                    up_h,
                    if has_inject { inject_h } else { 0 },
                    &mut out,
                    HC,
                    HIDDEN,
                    LOW_RANK,
                    RMS_EPS,
                    bf16,
                )
                .expect("device HC read");
            let (expected_mixed, expected_inject) = hc_chain_host_read(
                HC,
                HIDDEN,
                LOW_RANK,
                RMS_EPS,
                bf16,
                &residual,
                &norm,
                &down,
                &up,
                has_inject.then_some(inject.as_slice()),
            );
            assert_f32_close(
                &out[..HIDDEN],
                &expected_mixed,
                2e-4,
                &format!("HC read mixed bf16={bf16} inject={has_inject}"),
            );
            match (&expected_inject, has_inject) {
                (Some(expected), true) => assert_f32_close(
                    &out[HIDDEN..],
                    expected,
                    1e-4,
                    &format!("HC read inject bf16={bf16}"),
                ),
                (None, false) => assert_eq!(out.len(), HIDDEN),
                _ => panic!("inject reference mismatch"),
            }
        }
        for handle in weights.drain(..) {
            let _ = backend.free_raw(handle);
        }
    }

    fn moe_chain_matvec(weights: &[f32], rows: usize, cols: usize, input: &[f32]) -> Vec<f32> {
        (0..rows)
            .map(|row| {
                let mut acc = 0.0f32;
                for col in 0..cols {
                    acc += weights[row * cols + col] * input[col];
                }
                acc
            })
            .collect()
    }

    /// Device parity for the single-token MoE device-chain primitives:
    /// `moe_route_device` (quad GEMV into the device projection buffer, only
    /// router logits copied back) -> host top-k/weights -> `moe_step_device`
    /// (routed gate/up + down from the device input, shared activation + down,
    /// rank-ordered combine). The routed half of the reference is the existing
    /// per-expert fused batch kernel, and the shared half is the host scalar
    /// reference. Skipped when no CUDA device/launcher/module is available.
    #[test]
    fn moe_device_chain_matches_host_reference_when_cuda_available() {
        let backend = CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping CUDA MoE device-chain parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        const HIDDEN: usize = 128;
        const INTERMEDIATE: usize = 64;
        const ROUTER_ROWS: usize = 8;
        const TOP_K: usize = 3;
        let router = gdn_chain_lcg(ROUTER_ROWS * HIDDEN, 0x101, 0.25);
        let shared_gate = gdn_chain_lcg(INTERMEDIATE * HIDDEN, 0x202, 0.25);
        let shared_up = gdn_chain_lcg(INTERMEDIATE * HIDDEN, 0x303, 0.25);
        let shared_down = gdn_chain_lcg(HIDDEN * INTERMEDIATE, 0x404, 0.25);
        let scalar_gate = gdn_chain_lcg(HIDDEN, 0x505, 0.25);
        let input = gdn_chain_lcg(HIDDEN, 0x707, 1.0);
        let dtype = DType::Q2_0;
        let block_bytes = dtype.block_bytes();
        let block_elements = dtype.block_elements();
        let geometry = MoeExpertGeometry {
            dtype: dtype.ggml_type_id() as i32,
            block_bytes,
            block_elements,
        };
        let mut per_expert = Vec::with_capacity(ROUTER_ROWS);
        for expert in 0..ROUTER_ROWS {
            let gate =
                synthetic_quant_raw(dtype, INTERMEDIATE, HIDDEN, 0x600 + expert as u64 * 10 + 1);
            let up =
                synthetic_quant_raw(dtype, INTERMEDIATE, HIDDEN, 0x600 + expert as u64 * 10 + 2);
            let down =
                synthetic_quant_raw(dtype, HIDDEN, INTERMEDIATE, 0x600 + expert as u64 * 10 + 3);
            let gate_h = backend.upload_raw(&gate).expect("upload gate expert");
            let up_h = backend.upload_raw(&up).expect("upload up expert");
            let down_h = backend.upload_raw(&down).expect("upload down expert");
            per_expert.push((gate_h, up_h, down_h));
        }
        let router_h = gdn_chain_upload(&backend, &router);
        let shared_gate_h = gdn_chain_upload(&backend, &shared_gate);
        let shared_up_h = gdn_chain_upload(&backend, &shared_up);
        let shared_down_h = gdn_chain_upload(&backend, &shared_down);
        let input_h = gdn_chain_upload(&backend, &vec![0.0f32; HIDDEN]);
        let proj_h = gdn_chain_upload(&backend, &vec![0.0f32; ROUTER_ROWS + 2 * INTERMEDIATE]);
        let intermediate_h = gdn_chain_upload(&backend, &vec![0.0f32; TOP_K * INTERMEDIATE]);
        let expert_out_h = gdn_chain_upload(&backend, &vec![0.0f32; TOP_K * HIDDEN]);
        let shared_act_h = gdn_chain_upload(&backend, &vec![0.0f32; INTERMEDIATE]);
        let shared_out_h = gdn_chain_upload(&backend, &vec![0.0f32; HIDDEN]);
        let combined_h = gdn_chain_upload(&backend, &vec![0.0f32; HIDDEN]);
        let buffers = MoeStepBuffers {
            intermediate_handle: intermediate_h,
            expert_out_handle: expert_out_h,
            shared_act_handle: shared_act_h,
            shared_out_handle: shared_out_h,
            combined_handle: combined_h,
        };

        let mut logits = vec![0.0f32; ROUTER_ROWS];
        backend
            .moe_route_device(
                &input,
                input_h,
                router_h,
                ROUTER_ROWS,
                shared_gate_h,
                shared_up_h,
                INTERMEDIATE,
                proj_h,
                &mut logits,
                HIDDEN,
            )
            .expect("device MoE route step");
        let expected_logits = moe_chain_matvec(&router, ROUTER_ROWS, HIDDEN, &input);
        assert_f32_close(&logits, &expected_logits, 1e-3, "MoE route logits");

        // Host top-k / softmax mirroring `route_weights` (normalized, scale 1).
        let mut order: Vec<usize> = (0..ROUTER_ROWS).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
        order.truncate(TOP_K);
        let selected: Vec<f32> = order.iter().map(|&expert| logits[expert]).collect();
        let max = selected[0];
        let exps: Vec<f32> = selected.iter().map(|value| (value - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let weights: Vec<f32> = exps.iter().map(|value| value / sum).collect();

        // Existing per-expert GPU path for the routed reference, in rank order.
        let gate_handles: Vec<u64> = order.iter().map(|&expert| per_expert[expert].0).collect();
        let up_handles: Vec<u64> = order.iter().map(|&expert| per_expert[expert].1).collect();
        let down_handles: Vec<u64> = order.iter().map(|&expert| per_expert[expert].2).collect();
        let reference_experts = backend
            .expert_fused_batch(
                &gate_handles,
                &up_handles,
                &down_handles,
                &input,
                HIDDEN,
                INTERMEDIATE,
                geometry.dtype,
                geometry.block_bytes,
                geometry.block_elements,
                geometry.dtype,
                geometry.block_bytes,
                geometry.block_elements,
            )
            .expect("reference expert fused batch");
        assert_eq!(reference_experts.len(), TOP_K * HIDDEN);

        // Host scalar reference for the shared expert.
        let gate_values = moe_chain_matvec(&shared_gate, INTERMEDIATE, HIDDEN, &input);
        let up_values = moe_chain_matvec(&shared_up, INTERMEDIATE, HIDDEN, &input);
        let activation: Vec<f32> = gate_values
            .iter()
            .zip(&up_values)
            .map(|(&gate, &up)| (gate * (1.0f32 / (1.0f32 + (-gate).exp()))) * up)
            .collect();
        let shared_output = moe_chain_matvec(&shared_down, HIDDEN, INTERMEDIATE, &activation);
        let mut gate_dot = 0.0f32;
        for (weight, value) in scalar_gate.iter().zip(&input) {
            gate_dot += weight * value;
        }
        let scale = 1.0f32 / (1.0f32 + (-gate_dot).exp());

        for (has_scale, shared_multiplier) in [(true, scale), (false, 1.0f32)] {
            let mut expected = vec![0.0f32; HIDDEN];
            for (rank, &weight) in weights.iter().enumerate() {
                for (slot, value) in expected
                    .iter_mut()
                    .zip(&reference_experts[rank * HIDDEN..(rank + 1) * HIDDEN])
                {
                    *slot += weight * value;
                }
            }
            for (slot, &value) in expected.iter_mut().zip(&shared_output) {
                *slot += value * shared_multiplier;
            }
            let mut actual = vec![0.0f32; HIDDEN];
            backend
                .moe_step_device(
                    input_h,
                    proj_h,
                    &gate_handles,
                    &up_handles,
                    &down_handles,
                    &weights,
                    HIDDEN,
                    INTERMEDIATE,
                    ROUTER_ROWS,
                    geometry,
                    geometry,
                    shared_down_h,
                    has_scale.then_some(scale),
                    buffers,
                    &mut actual,
                )
                .expect("device MoE step");
            assert_f32_close(
                &actual,
                &expected,
                1e-4,
                &format!("MoE device chain output (shared scale {has_scale})"),
            );
        }

        for handle in [
            router_h,
            shared_gate_h,
            shared_up_h,
            shared_down_h,
            input_h,
            proj_h,
            intermediate_h,
            expert_out_h,
            shared_act_h,
            shared_out_h,
            combined_h,
        ] {
            let _ = backend.free_raw(handle);
        }
        for (gate_h, up_h, down_h) in per_expert {
            let _ = backend.free_raw(gate_h);
            let _ = backend.free_raw(up_h);
            let _ = backend.free_raw(down_h);
        }
    }

    /// Host mirror of `Qwen4Moe::route_weights`: `moe_top_k_route` plus the
    /// normalized (`top-k softmax * scale`) or unnormalized
    /// (`softmax(all logits)[expert] * scale`) weights.
    fn host_reference_route(
        logits: &[f32],
        top_k: usize,
        normalize_top_k_weights: bool,
        expert_weight_scale: f32,
    ) -> (Vec<usize>, Vec<f32>) {
        let base = crate::forward::moe_top_k_route(logits, top_k).expect("host route");
        let weights: Vec<f32> = if normalize_top_k_weights {
            base.weights
                .iter()
                .map(|weight| weight * expert_weight_scale)
                .collect()
        } else {
            let probabilities = crate::forward::softmax(logits).expect("host softmax");
            base.experts
                .iter()
                .map(|&expert| probabilities[expert] * expert_weight_scale)
                .collect()
        };
        (base.experts, weights)
    }

    /// Device top-k kernel parity with the host `moe_top_k_route` + both
    /// `route_weights` formulas: descending `total_cmp` order with a
    /// lower-index tie-break (duplicates, all-equal, ±0.0, and a 600-row
    /// vector that exercises the strided block loop), normalized and
    /// unnormalized weights, plus status 1 (missing handle) and status 2
    /// (non-finite logits). Skips when no CUDA device/launcher/module is
    /// available.
    #[test]
    fn moe_topk_device_matches_host_route_when_cuda_available() {
        let backend = CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping CUDA MoE top-k parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        let mut lcg_state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f32 = || {
            lcg_state = lcg_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((lcg_state >> 40) as u32) as f32 / 16_777_216.0) - 0.5
        };
        let mut large = vec![0.0f32; 600];
        for value in &mut large {
            *value = (next_f32() * 4.0).round() / 4.0;
        }
        let variants: Vec<Vec<f32>> = vec![
            vec![
                0.25, -0.5, 0.25, 3.0, -0.5, 2.0, 3.0, 0.0, -0.0, 1.5, 2.0, 0.25,
            ],
            vec![1.0; 12],
            vec![
                -0.0, 0.0, -0.0, 0.0, 1.0, -1.0, 0.5, 0.5, 0.5, -0.5, -0.5, 0.0,
            ],
            large,
        ];
        let mut max_weight_diff = 0.0f32;
        for (variant, logits) in variants.iter().enumerate() {
            let n = logits.len();
            let logits_h = gdn_chain_upload(&backend, logits);
            // Dummy nonzero handles: the top-k kernel only checks for zeros.
            let table: Vec<u64> = (0..(3 * n)).map(|index| 0x1000 + index as u64).collect();
            let table_bytes: Vec<u8> = table.iter().flat_map(|value| value.to_le_bytes()).collect();
            let table_h = backend.upload_raw(&table_bytes).expect("upload table");
            for &top_k in &[1usize, 4, 12] {
                for &normalize in &[true, false] {
                    for &scale in &[1.0f32, 2.5, 0.5] {
                        let (expected_ids, expected_weights) =
                            host_reference_route(logits, top_k, normalize, scale);
                        let mut ids = vec![0i32; top_k];
                        let mut weights = vec![0.0f32; top_k];
                        let status = backend
                            .moe_topk_device(
                                logits_h,
                                n,
                                top_k,
                                normalize,
                                scale,
                                table_h,
                                &mut ids,
                                &mut weights,
                            )
                            .expect("device top-k");
                        assert_eq!(
                            status, 0,
                            "variant {variant} top_k {top_k} normalize {normalize}"
                        );
                        let ids_usize: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
                        assert_eq!(
                            ids_usize, expected_ids,
                            "variant {variant} top_k {top_k} normalize {normalize}: tie-break/order differs"
                        );
                        for (rank, (actual, expected)) in
                            weights.iter().zip(&expected_weights).enumerate()
                        {
                            let diff = (actual - expected).abs();
                            max_weight_diff = max_weight_diff.max(diff);
                            assert!(
                                diff <= 1e-6,
                                "variant {variant} top_k {top_k} normalize {normalize} scale {scale} rank {rank}: {actual} vs {expected}"
                            );
                        }
                    }
                }
            }
            // status 1: the top-1 expert has no resident handle.
            let (top1, _) = host_reference_route(logits, 1, true, 1.0);
            let mut masked = table.clone();
            masked[top1[0]] = 0;
            let masked_bytes: Vec<u8> = masked
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let masked_h = backend
                .upload_raw(&masked_bytes)
                .expect("upload masked table");
            let mut ids = vec![0i32; 4];
            let mut weights = vec![0.0f32; 4];
            let status = backend
                .moe_topk_device(logits_h, n, 4, true, 1.0, masked_h, &mut ids, &mut weights)
                .expect("device top-k status 1");
            assert_eq!(status, 1, "missing resident handle must be reported");
            let _ = backend.free_raw(masked_h);
            let _ = backend.free_raw(table_h);
            let _ = backend.free_raw(logits_h);
        }
        // status 2: non-finite logits.
        let nan_logits = vec![0.5f32, f32::NAN, 1.0, -1.0];
        let nan_h = gdn_chain_upload(&backend, &nan_logits);
        let table: Vec<u64> = (0..12).map(|index| 0x2000 + index as u64).collect();
        let table_bytes: Vec<u8> = table.iter().flat_map(|value| value.to_le_bytes()).collect();
        let table_h = backend.upload_raw(&table_bytes).expect("upload table");
        let mut ids = vec![0i32; 2];
        let mut weights = vec![0.0f32; 2];
        let status = backend
            .moe_topk_device(nan_h, 4, 2, true, 1.0, table_h, &mut ids, &mut weights)
            .expect("device top-k status 2");
        assert_eq!(status, 2, "non-finite logits must be reported");
        let _ = backend.free_raw(nan_h);
        let _ = backend.free_raw(table_h);
        eprintln!("MoE device top-k max |weight diff| vs host = {max_weight_diff:.3e}");
        assert!(max_weight_diff <= 1e-6);
    }

    /// Full indirect chain parity: device top-k/weights, indexed routed expert
    /// kernels through the per-layer handle table, and combine with the device
    /// weights, against the host reference for both weight formulas, both
    /// shared-scale modes, and a status-1 missing-handle selection.
    #[test]
    fn moe_indirect_step_matches_host_reference_when_cuda_available() {
        let backend = CudaBackend::open();
        if !backend.is_accelerated() {
            eprintln!(
                "skipping CUDA MoE indirect parity: {:?}",
                backend.fallback_reason()
            );
            return;
        }
        const HIDDEN: usize = 128;
        const INTERMEDIATE: usize = 64;
        const ROUTER_ROWS: usize = 8;
        const TOP_K: usize = 3;
        let router = gdn_chain_lcg(ROUTER_ROWS * HIDDEN, 0x101, 0.25);
        let shared_gate = gdn_chain_lcg(INTERMEDIATE * HIDDEN, 0x202, 0.25);
        let shared_up = gdn_chain_lcg(INTERMEDIATE * HIDDEN, 0x303, 0.25);
        let shared_down = gdn_chain_lcg(HIDDEN * INTERMEDIATE, 0x404, 0.25);
        let scalar_gate = gdn_chain_lcg(HIDDEN, 0x505, 0.25);
        let input = gdn_chain_lcg(HIDDEN, 0x707, 1.0);
        let dtype = DType::Q2_0;
        let geometry = MoeExpertGeometry {
            dtype: dtype.ggml_type_id() as i32,
            block_bytes: dtype.block_bytes(),
            block_elements: dtype.block_elements(),
        };
        let mut per_expert = Vec::with_capacity(ROUTER_ROWS);
        for expert in 0..ROUTER_ROWS {
            let gate =
                synthetic_quant_raw(dtype, INTERMEDIATE, HIDDEN, 0x600 + expert as u64 * 10 + 1);
            let up =
                synthetic_quant_raw(dtype, INTERMEDIATE, HIDDEN, 0x600 + expert as u64 * 10 + 2);
            let down =
                synthetic_quant_raw(dtype, HIDDEN, INTERMEDIATE, 0x600 + expert as u64 * 10 + 3);
            per_expert.push((
                backend.upload_raw(&gate).expect("upload gate expert"),
                backend.upload_raw(&up).expect("upload up expert"),
                backend.upload_raw(&down).expect("upload down expert"),
            ));
        }
        let router_h = gdn_chain_upload(&backend, &router);
        let shared_gate_h = gdn_chain_upload(&backend, &shared_gate);
        let shared_up_h = gdn_chain_upload(&backend, &shared_up);
        let shared_down_h = gdn_chain_upload(&backend, &shared_down);
        let input_h = gdn_chain_upload(&backend, &vec![0.0f32; HIDDEN]);
        let proj_h = gdn_chain_upload(&backend, &vec![0.0f32; ROUTER_ROWS + 2 * INTERMEDIATE]);
        let buffers = MoeStepBuffers {
            intermediate_handle: gdn_chain_upload(&backend, &vec![0.0f32; TOP_K * INTERMEDIATE]),
            expert_out_handle: gdn_chain_upload(&backend, &vec![0.0f32; TOP_K * HIDDEN]),
            shared_act_handle: gdn_chain_upload(&backend, &vec![0.0f32; INTERMEDIATE]),
            shared_out_handle: gdn_chain_upload(&backend, &vec![0.0f32; HIDDEN]),
            combined_handle: gdn_chain_upload(&backend, &vec![0.0f32; HIDDEN]),
        };
        let ids_h = backend
            .upload_raw(&vec![0u8; TOP_K * 4])
            .expect("ids buffer");
        let weights_h = backend
            .upload_raw(&vec![0u8; TOP_K * 4])
            .expect("weights buffer");
        let status_h = backend.upload_raw(&[0u8; 4]).expect("status buffer");
        // Table layout: gate[ROUTER_ROWS] | up[ROUTER_ROWS] | down[ROUTER_ROWS].
        let mut table = vec![0u64; ROUTER_ROWS * 3];
        for (expert, (gate_h, up_h, down_h)) in per_expert.iter().enumerate() {
            table[expert] = *gate_h;
            table[ROUTER_ROWS + expert] = *up_h;
            table[2 * ROUTER_ROWS + expert] = *down_h;
        }
        let table_bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        let table_h = backend.upload_raw(&table_bytes).expect("table buffer");
        let expected_logits = moe_chain_matvec(&router, ROUTER_ROWS, HIDDEN, &input);
        // Host shared reference.
        let gate_values = moe_chain_matvec(&shared_gate, INTERMEDIATE, HIDDEN, &input);
        let up_values = moe_chain_matvec(&shared_up, INTERMEDIATE, HIDDEN, &input);
        let activation: Vec<f32> = gate_values
            .iter()
            .zip(&up_values)
            .map(|(&gate, &up)| (gate * (1.0f32 / (1.0f32 + (-gate).exp()))) * up)
            .collect();
        let shared_output = moe_chain_matvec(&shared_down, HIDDEN, INTERMEDIATE, &activation);
        let mut gate_dot = 0.0f32;
        for (weight, value) in scalar_gate.iter().zip(&input) {
            gate_dot += weight * value;
        }
        let shared_scale = 1.0f32 / (1.0f32 + (-gate_dot).exp());
        for normalize in [true, false] {
            for (has_scale, shared_multiplier) in [(true, shared_scale), (false, 1.0f32)] {
                let mut actual = vec![0.0f32; HIDDEN];
                let mut ids = vec![0i32; TOP_K];
                let mut weights = vec![0.0f32; TOP_K];
                let status = backend
                    .moe_step_device_indirect(
                        &input,
                        input_h,
                        router_h,
                        ROUTER_ROWS,
                        shared_gate_h,
                        shared_up_h,
                        INTERMEDIATE,
                        proj_h,
                        TOP_K,
                        normalize,
                        1.75,
                        HIDDEN,
                        INTERMEDIATE,
                        geometry,
                        geometry,
                        shared_down_h,
                        has_scale.then_some(shared_scale),
                        MoeIndirectBuffers {
                            ids_handle: ids_h,
                            weights_handle: weights_h,
                            status_handle: status_h,
                            handle_table_handle: table_h,
                        },
                        buffers,
                        &mut actual,
                        &mut ids,
                        &mut weights,
                    )
                    .expect("indirect MoE step");
                assert_eq!(status, 0, "indirect chain must succeed with a full table");
                let (expected_ids, expected_weights) =
                    host_reference_route(&expected_logits, TOP_K, normalize, 1.75);
                let ids_usize: Vec<usize> = ids.iter().map(|&id| id as usize).collect();
                assert_eq!(ids_usize, expected_ids);
                for (actual, expected) in weights.iter().zip(&expected_weights) {
                    assert!(
                        (actual - expected).abs() <= 1e-6,
                        "order weights {actual} vs host {expected}"
                    );
                }
                let gate_handles: Vec<u64> =
                    expected_ids.iter().map(|&e| per_expert[e].0).collect();
                let up_handles: Vec<u64> = expected_ids.iter().map(|&e| per_expert[e].1).collect();
                let down_handles: Vec<u64> =
                    expected_ids.iter().map(|&e| per_expert[e].2).collect();
                let reference_experts = backend
                    .expert_fused_batch(
                        &gate_handles,
                        &up_handles,
                        &down_handles,
                        &input,
                        HIDDEN,
                        INTERMEDIATE,
                        geometry.dtype,
                        geometry.block_bytes,
                        geometry.block_elements,
                        geometry.dtype,
                        geometry.block_bytes,
                        geometry.block_elements,
                    )
                    .expect("reference expert fused batch");
                let mut expected = vec![0.0f32; HIDDEN];
                for (rank, &weight) in expected_weights.iter().enumerate() {
                    for (slot, value) in expected
                        .iter_mut()
                        .zip(&reference_experts[rank * HIDDEN..(rank + 1) * HIDDEN])
                    {
                        *slot += weight * value;
                    }
                }
                for (slot, &value) in expected.iter_mut().zip(&shared_output) {
                    *slot += value * shared_multiplier;
                }
                assert_f32_close(
                    &actual,
                    &expected,
                    1e-4,
                    &format!(
                        "indirect MoE output (normalize {normalize}, shared scale {has_scale})"
                    ),
                );
            }
        }
        // Status 1: mask the host top-1 expert's gate handle; ids/weights stay
        // valid, the output is discarded by the caller.
        let (top1, _) = host_reference_route(&expected_logits, TOP_K, true, 1.0);
        let mut masked = table.clone();
        masked[top1[0]] = 0;
        let masked_bytes: Vec<u8> = masked.iter().flat_map(|v| v.to_le_bytes()).collect();
        let masked_h = backend.upload_raw(&masked_bytes).expect("masked table");
        let mut actual = vec![0.0f32; HIDDEN];
        let mut ids = vec![0i32; TOP_K];
        let mut weights = vec![0.0f32; TOP_K];
        let status = backend
            .moe_step_device_indirect(
                &input,
                input_h,
                router_h,
                ROUTER_ROWS,
                shared_gate_h,
                shared_up_h,
                INTERMEDIATE,
                proj_h,
                TOP_K,
                true,
                1.0,
                HIDDEN,
                INTERMEDIATE,
                geometry,
                geometry,
                shared_down_h,
                Some(shared_scale),
                MoeIndirectBuffers {
                    ids_handle: ids_h,
                    weights_handle: weights_h,
                    status_handle: status_h,
                    handle_table_handle: masked_h,
                },
                buffers,
                &mut actual,
                &mut ids,
                &mut weights,
            )
            .expect("indirect step status 1");
        assert_eq!(status, 1, "masked handle must surface as status 1");
        assert_eq!(ids.iter().map(|&id| id as usize).collect::<Vec<_>>(), top1);
        let _ = backend.free_raw(masked_h);
        for handle in [
            router_h,
            shared_gate_h,
            shared_up_h,
            shared_down_h,
            input_h,
            proj_h,
            buffers.intermediate_handle,
            buffers.expert_out_handle,
            buffers.shared_act_handle,
            buffers.shared_out_handle,
            buffers.combined_handle,
            ids_h,
            weights_h,
            status_h,
            table_h,
        ] {
            let _ = backend.free_raw(handle);
        }
        for (gate_h, up_h, down_h) in per_expert {
            let _ = backend.free_raw(gate_h);
            let _ = backend.free_raw(up_h);
            let _ = backend.free_raw(down_h);
        }
    }
}
