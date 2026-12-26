//! HIP backend groundwork for the BitInf engine.
//!
//! This module adds the HIP side of the accelerator boundary without
//! pretending a GPU path works on hosts that have no HIP toolchain:
//!
//! * `hip/kernels.hip` contains kernel source for F32 GEMV, tiled matmul,
//!   softmax, single-head scaled dot-product attention (scores+softmax and
//!   weighted sum), and RMSNorm, plus host-side C ABI launchers that load an
//!   HSACO module via the HIP module API, allocate/copy device buffers, and
//!   launch each kernel. The source is embedded with [`include_str!`] and is
//!   exposed as [`HIP_KERNEL_SOURCE`].
//! * [`probe_hip`] reports compile-time feature state ([`HIP_FEATURE_ENABLED`],
//!   driven by the optional Cargo feature `hip`), the runtime policy
//!   (`BITINF_HIP=off|0|false|cpu|disabled` disables), tool/driver probes
//!   (`hipcc --version`, `rocm-smi`/`rocminfo`), and dynamic-loader
//!   prerequisites (`libamdhip64`, launcher library, HSACO module paths). Tool
//!   probes are process based; the launch binding is loaded dynamically via
//!   `dlopen` ([`HIP_DRIVER_BINDING_LINKED`] is `true`).
//! * [`HipBackend::open`] uses [`open_hip_device`], which dynamically opens
//!   `libamdhip64`, a compiled launcher shared library, and an HSACO module
//!   image via `dlopen`; when they are absent it records the typed reason and
//!   runs the scalar CPU fallback for GEMV, matmul, softmax, attention, and
//!   RMSNorm. [`open_hip_device`] exposes the typed [`HipError::Unavailable`]
//!   error directly for callers that need it. Optional environment overrides:
//!   `BITINF_HIP_LIB` (runtime library), `BITINF_HIP_LAUNCHER` (compiled
//!   launcher `.so`/`.dylib`), and `BITINF_HIP_MODULE` (HSACO code object).
//!   Defaults search standard library names and `libbitinf_hip_launch.*` /
//!   `kernels.hsaco` candidates relative to the working directory and crate
//!   source tree. `scripts/build-gpu-launchers.sh` builds
//!   `libbitinf_hip_launch.so`, `kernels.hsaco`, and `kernels_hip.o` with real
//!   hipcc when ROCm is installed; it also supports `--dry-run`.
//!
//! # Status: kernel source statically checked; GPU paths untested
//!
//! The development host for this slice is macOS arm64 (Apple Silicon) with no
//! `hipcc`, no ROCm toolkit, and no AMD driver. `hip/kernels.hip` (device
//! kernels plus host C ABI launcher wrappers) is statically compile-checked
//! with clang 19 in HIP host/device mode using minimal stub runtime headers
//! (`scripts/check-gpu-kernels.sh`); no real hipcc/nvcc build, driver launch,
//! or GPU execution has run, and on this host the Rust device methods return
//! [`HipError::Unavailable`] rather than launching kernels. Tests cover probe consistency, configuration parsing, kernel-source presence, typed
//! input validation, and CPU-fallback numerics.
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
//! and invalid scales/epsilons are rejected with typed [`HipError`] values.
#![allow(unexpected_cfgs)]

#[cfg(unix)]
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;

/// Embedded HIP kernel source (`crates/bitinf-engine/hip/kernels.hip`).
pub const HIP_KERNEL_SOURCE: &str = include_str!("../hip/kernels.hip");

/// Compile-time feature state. The current manifest does not declare a `hip`
/// feature, so this is `false` unless the crate is built with that feature
/// added.
pub const HIP_FEATURE_ENABLED: bool = cfg!(feature = "hip");

/// Whether the dynamic HIP runtime/module launch loader is compiled in.
///
/// The loader resolves `libamdhip64` and a compiled launcher library with
/// `dlopen`/`dlsym` at runtime; it still returns [`HipError::Unavailable`]
/// when no driver/module/GPU is present (as on the macOS development host).
pub const HIP_DRIVER_BINDING_LINKED: bool = true;

/// Kernel entry points provided by [`HIP_KERNEL_SOURCE`].
pub const HIP_KERNEL_NAMES: &[&str] = &[
    "bi_gemv_f32",
    "bi_matmul_f32",
    "bi_softmax_f32",
    "bi_attention_scores_softmax_f32",
    "bi_attention_weighted_sum_f32",
    "bi_rmsnorm_f32",
];

/// C ABI symbols exported by the compiled HIP launcher library and resolved
/// with `dlsym` by the dynamic loader.
pub const HIP_LAUNCHER_SYMBOLS: &[&str] = &[
    "bi_hip_load_module",
    "bi_hip_unload_module",
    "bi_hip_gemv_f32",
    "bi_hip_matmul_f32",
    "bi_hip_softmax_f32",
    "bi_hip_attention_f32",
    "bi_hip_rms_norm_f32",
];

/// Typed failure of HIP probing, validation, or device execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HipError {
    /// No executable HIP path exists (no feature, toolchain, driver, or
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

impl HipError {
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

impl fmt::Display for HipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable { detail } => write!(f, "HIP backend unavailable: {detail}"),
            Self::Shape { operation, detail } => {
                write!(
                    f,
                    "HIP operation `{operation}` rejected its input shape: {detail}"
                )
            }
            Self::InvalidArgument { operation, detail } => {
                write!(f, "HIP operation `{operation}` rejected a value: {detail}")
            }
        }
    }
}

impl std::error::Error for HipError {}

/// Runtime toggle for HIP selection, read from `BITINF_HIP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceleratorPolicy {
    /// Probe and use HIP when an executable path exists; otherwise CPU.
    Auto,
    /// Keep all operations on the CPU scalar fallback.
    Disabled,
}

impl AcceleratorPolicy {
    /// Parse `BITINF_HIP`: `off`, `0`, `false`, `cpu`, `disable`, or
    /// `disabled` (case-insensitive, trimmed) disable HIP; every other value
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

/// Effective HIP policy for the calling process.
pub fn hip_policy() -> AcceleratorPolicy {
    AcceleratorPolicy::parse(std::env::var("BITINF_HIP").ok().as_deref())
}

/// Location and first version line of the `hipcc` executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolchainInfo {
    pub path: PathBuf,
    pub version: String,
}

/// Result summary of the HIP device/driver probe tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverInfo {
    pub tool: String,
    pub summary: String,
}

/// Result of compile-time/feature/tool/driver probing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HipProbe {
    /// `cfg!(feature = "hip")` at compile time.
    pub compile_feature: bool,
    /// Effective `BITINF_HIP` policy.
    pub policy: AcceleratorPolicy,
    /// `hipcc --version` result, when `hipcc` was found and ran successfully.
    pub toolchain: Option<ToolchainInfo>,
    /// `rocm-smi` device summary, when it was found and ran successfully.
    pub driver: Option<DriverInfo>,
    /// Feature enabled, policy Auto, and both toolchain and driver probes passed.
    pub toolchain_ready: bool,
    /// Policy Auto and dynamic-loader prerequisites (libamdhip64/launcher/module)
    /// were discovered; actual module loading and execution happen in
    /// [`open_hip_device`].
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

fn find_hipcc() -> Option<ToolchainInfo> {
    let mut candidates = Vec::new();
    for variable in ["ROCM_PATH", "HIP_PATH"] {
        if let Some(root) = std::env::var_os(variable) {
            candidates.push(PathBuf::from(root).join("bin").join("hipcc"));
        }
    }
    candidates.push(PathBuf::from("hipcc"));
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

fn find_hip_driver() -> Option<DriverInfo> {
    if let Some(summary) = run_tool(Path::new("rocm-smi"), &["--showproductname"], &[]) {
        return Some(DriverInfo {
            tool: "rocm-smi".to_string(),
            summary,
        });
    }
    let summary = run_tool(Path::new("rocminfo"), &[], &["gfx", "Name:"])
        .or_else(|| run_tool(Path::new("rocminfo"), &[], &[]))?;
    Some(DriverInfo {
        tool: "rocminfo".to_string(),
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

#[cfg(unix)]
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

#[cfg(unix)]
#[derive(Clone, Copy)]
struct HipLaunchFns {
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

#[cfg(unix)]
fn hip_error_buffer(buffer: &[c_char]) -> String {
    let bytes: Vec<u8> = buffer
        .iter()
        .take_while(|&&value| value != 0)
        .map(|&value| value as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[cfg(unix)]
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

#[cfg(unix)]
fn open_named_library(
    env_var: &str,
    candidates: &[&str],
) -> Result<(String, DynamicLibrary), String> {
    let override_value = std::env::var(env_var).ok();
    open_named_library_with_override(override_value.as_deref(), candidates)
}

#[cfg(unix)]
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

#[cfg(unix)]
fn find_existing_file(env_var: &str, candidates: &[&str]) -> Result<PathBuf, String> {
    let override_value = std::env::var(env_var).ok();
    choose_existing_file(env_var, override_value.as_deref(), candidates, |path| {
        path.exists()
    })
}

fn prepare_module_image(image: Vec<u8>, _nul_terminate_non_elf: bool) -> Result<Vec<u8>, String> {
    if image.is_empty() {
        return Err("module image is empty".to_string());
    }
    Ok(image)
}

#[cfg(unix)]
fn read_module_image(env_var: &str, candidates: &[&str]) -> Result<(PathBuf, Vec<u8>), String> {
    let path = find_existing_file(env_var, candidates)?;
    let bytes = std::fs::read(&path)
        .map_err(|error| format!("failed to read module image {}: {error}", path.display()))?;
    let image = prepare_module_image(bytes, false)
        .map_err(|reason| format!("module image {}: {reason}", path.display()))?;
    Ok((path, image))
}

#[cfg(unix)]
struct HipDynamicRuntime {
    driver_name: String,
    _driver: DynamicLibrary,
    _launcher: DynamicLibrary,
    launcher_path: PathBuf,
    module_path: PathBuf,
    fns: HipLaunchFns,
}

#[cfg(unix)]
impl fmt::Debug for HipDynamicRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipDynamicRuntime")
            .field("driver_name", &self.driver_name)
            .field("launcher_path", &self.launcher_path)
            .field("module_path", &self.module_path)
            .finish()
    }
}

#[cfg(unix)]
impl Drop for HipDynamicRuntime {
    fn drop(&mut self) {
        unsafe {
            (self.fns.unload_module)();
        }
    }
}

#[cfg(unix)]
impl HipDynamicRuntime {
    fn project_symbols(library: &DynamicLibrary) -> Result<HipLaunchFns, String> {
        Ok(unsafe {
            HipLaunchFns {
                load_module: library.symbol("bi_hip_load_module")?,
                unload_module: library.symbol("bi_hip_unload_module")?,
                gemv_f32: library.symbol("bi_hip_gemv_f32")?,
                matmul_f32: library.symbol("bi_hip_matmul_f32")?,
                softmax_f32: library.symbol("bi_hip_softmax_f32")?,
                attention_f32: library.symbol("bi_hip_attention_f32")?,
                rms_norm_f32: library.symbol("bi_hip_rms_norm_f32")?,
            }
        })
    }

    fn load() -> Result<Self, String> {
        let (driver_name, driver) = open_named_library(
            "BITINF_HIP_LIB",
            &[
                "libamdhip64.so",
                "libamdhip64.so.6",
                "libamdhip64.so.5",
                "libamdhip64.dylib",
            ],
        )?;
        let launcher_path = find_existing_file(
            "BITINF_HIP_LAUNCHER",
            &[
                "libbitinf_hip_launch.so",
                "libbitinf_hip_launch.dylib",
                "crates/bitinf-engine/hip/libbitinf_hip_launch.so",
                "crates/bitinf-engine/hip/libbitinf_hip_launch.dylib",
            ],
        )?;
        let launcher_name = launcher_path.to_string_lossy().into_owned();
        let launcher = unsafe { DynamicLibrary::open(&launcher_name) }
            .map_err(|error| format!("HIP launcher library unavailable: {error}"))?;
        let fns = Self::project_symbols(&launcher)
            .map_err(|error| format!("HIP launcher symbols unavailable: {error}"))?;
        let (module_path, image) = read_module_image(
            "BITINF_HIP_MODULE",
            &[
                "kernels.hsaco",
                "crates/bitinf-engine/hip/kernels.hsaco",
                "kernels.code",
            ],
        )?;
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
                "bi_hip_load_module failed (code {code}): {}",
                hip_error_buffer(&error_buffer)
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
        let (driver_name, _driver) = open_named_library(
            "BITINF_HIP_LIB",
            &[
                "libamdhip64.so",
                "libamdhip64.so.6",
                "libamdhip64.so.5",
                "libamdhip64.dylib",
            ],
        )?;
        let launcher_path = find_existing_file(
            "BITINF_HIP_LAUNCHER",
            &[
                "libbitinf_hip_launch.so",
                "libbitinf_hip_launch.dylib",
                "crates/bitinf-engine/hip/libbitinf_hip_launch.so",
                "crates/bitinf-engine/hip/libbitinf_hip_launch.dylib",
            ],
        )?;
        let module_path = find_existing_file(
            "BITINF_HIP_MODULE",
            &[
                "kernels.hsaco",
                "crates/bitinf-engine/hip/kernels.hsaco",
                "kernels.code",
            ],
        )?;
        Ok(format!(
            "driver={driver_name}, launcher={}, module={}",
            launcher_path.display(),
            module_path.display()
        ))
    }

    fn launch_error(operation: &str, code: c_int, error_buffer: &[c_char]) -> HipError {
        let detail = hip_error_buffer(error_buffer);
        HipError::Unavailable {
            detail: if detail.is_empty() {
                format!("HIP launch `{operation}` failed with code {code}")
            } else {
                format!("HIP launch `{operation}` failed (code {code}): {detail}")
            },
        }
    }

    fn gemv_f32(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, HipError> {
        let rows_i = c_int::try_from(rows)
            .map_err(|_| HipError::shape("gemv_f32", format!("rows {rows} exceeds i32")))?;
        let cols_i = c_int::try_from(cols)
            .map_err(|_| HipError::shape("gemv_f32", format!("cols {cols} exceeds i32")))?;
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
    ) -> Result<Vec<f32>, HipError> {
        let rows_i = c_int::try_from(rows)
            .map_err(|_| HipError::shape("matmul_f32", format!("rows {rows} exceeds i32")))?;
        let inner_i = c_int::try_from(inner)
            .map_err(|_| HipError::shape("matmul_f32", format!("inner {inner} exceeds i32")))?;
        let cols_i = c_int::try_from(cols)
            .map_err(|_| HipError::shape("matmul_f32", format!("cols {cols} exceeds i32")))?;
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

    fn softmax_f32(&self, input: &[f32]) -> Result<Vec<f32>, HipError> {
        let n = c_int::try_from(input.len()).map_err(|_| {
            HipError::shape("softmax_f32", format!("n {} exceeds i32", input.len()))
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
    ) -> Result<Vec<f32>, HipError> {
        let queries_i = c_int::try_from(queries).map_err(|_| {
            HipError::shape("attention_f32", format!("queries {queries} exceeds i32"))
        })?;
        let keys_i = c_int::try_from(keys)
            .map_err(|_| HipError::shape("attention_f32", format!("keys {keys} exceeds i32")))?;
        let head_dim_i = c_int::try_from(head_dim).map_err(|_| {
            HipError::shape("attention_f32", format!("head_dim {head_dim} exceeds i32"))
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

    fn rms_norm_f32(&self, input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, HipError> {
        let n = c_int::try_from(input.len()).map_err(|_| {
            HipError::shape("rms_norm_f32", format!("n {} exceeds i32", input.len()))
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

#[cfg(not(unix))]
struct HipDynamicRuntime {
    driver_name: String,
    module_path: PathBuf,
}

#[cfg(not(unix))]
impl HipDynamicRuntime {
    fn load() -> Result<Self, String> {
        Err("HIP dynamic loader requires Unix dlopen support (BITINF_HIP unavailable on this platform)".to_string())
    }

    fn probe() -> Result<String, String> {
        Err("HIP dynamic loader requires Unix dlopen support (BITINF_HIP unavailable on this platform)".to_string())
    }

    fn unavailable(operation: &str) -> HipError {
        HipError::Unavailable {
            detail: format!("HIP dynamic launch `{operation}` requires Unix dlopen support"),
        }
    }

    fn gemv_f32(
        &self,
        _matrix: &[f32],
        _rows: usize,
        _cols: usize,
        _vector: &[f32],
    ) -> Result<Vec<f32>, HipError> {
        Err(Self::unavailable("gemv_f32"))
    }

    fn matmul_f32(
        &self,
        _lhs: &[f32],
        _rows: usize,
        _inner: usize,
        _rhs: &[f32],
        _cols: usize,
    ) -> Result<Vec<f32>, HipError> {
        Err(Self::unavailable("matmul_f32"))
    }

    fn softmax_f32(&self, _input: &[f32]) -> Result<Vec<f32>, HipError> {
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
    ) -> Result<Vec<f32>, HipError> {
        Err(Self::unavailable("attention_f32"))
    }

    fn rms_norm_f32(
        &self,
        _input: &[f32],
        _weight: &[f32],
        _eps: f32,
    ) -> Result<Vec<f32>, HipError> {
        Err(Self::unavailable("rms_norm_f32"))
    }
}

/// Probe compile-time feature state, `BITINF_HIP`, `hipcc`, `rocm-smi`/`rocminfo`,
/// and dynamic-loader prerequisites (libamdhip64/launcher/module paths).
///
/// On hosts without a HIP toolchain the probe completes successfully with
/// `toolchain` / `driver` set to `None` and `execution_available == false`;
/// tool failures are reported in `detail` rather than panicking.
pub fn probe_hip() -> HipProbe {
    let compile_feature = HIP_FEATURE_ENABLED;
    let policy = hip_policy();
    let toolchain = find_hipcc();
    let driver = find_hip_driver();
    let toolchain_ready = policy == AcceleratorPolicy::Auto
        && compile_feature
        && toolchain.is_some()
        && driver.is_some();
    let dynamic_probe = if policy == AcceleratorPolicy::Auto {
        HipDynamicRuntime::probe()
    } else {
        Err("HIP disabled by BITINF_HIP".to_string())
    };
    let execution_available = policy == AcceleratorPolicy::Auto && dynamic_probe.is_ok();
    let detail = if policy == AcceleratorPolicy::Disabled {
        "HIP disabled by BITINF_HIP".to_string()
    } else if let Ok(summary) = &dynamic_probe {
        format!("HIP dynamic loader ready: {summary}")
    } else {
        format!(
            "HIP dynamic loader unavailable: {} (hipcc found: {}, rocm-smi/rocminfo found: {})",
            dynamic_probe
                .as_ref()
                .err()
                .map(String::as_str)
                .unwrap_or("unknown"),
            toolchain.is_some(),
            driver.is_some()
        )
    };
    HipProbe {
        compile_feature,
        policy,
        toolchain,
        driver,
        toolchain_ready,
        execution_available,
        detail,
    }
}

/// An open HIP device handle backed by the dynamic runtime/module launcher.
#[derive(Clone)]
pub struct HipDevice {
    name: String,
    driver_tool: String,
    runtime: Rc<HipDynamicRuntime>,
}

impl fmt::Debug for HipDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipDevice")
            .field("name", &self.name)
            .field("driver_tool", &self.driver_tool)
            .finish()
    }
}

impl HipDevice {
    /// Device name reported by the probe/module.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Driver/launcher tool that reported the device.
    pub fn driver_tool(&self) -> &str {
        &self.driver_tool
    }

    fn gemv_f32(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, HipError> {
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
    ) -> Result<Vec<f32>, HipError> {
        validate_matmul(lhs, rows, inner, rhs, cols)?;
        self.runtime.matmul_f32(lhs, rows, inner, rhs, cols)
    }

    fn softmax_f32(&self, input: &[f32]) -> Result<Vec<f32>, HipError> {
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
    ) -> Result<Vec<f32>, HipError> {
        validate_attention(query, key, value, queries, keys, head_dim, causal, scale)?;
        self.runtime
            .attention_f32(query, key, value, queries, keys, head_dim, causal, scale)
    }

    fn rms_norm_f32(&self, input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, HipError> {
        validate_rms_norm(input, weight, eps)?;
        self.runtime.rms_norm_f32(input, weight, eps)
    }
}

/// Open the HIP device through the dynamic runtime/module launcher.
///
/// Returns [`HipError::Unavailable`] with the discovery/loading explanation
/// when `BITINF_HIP` disables HIP, libamdhip64 is absent, or the launcher/module
/// image cannot be opened. On the macOS development host this is always `Err`.
pub fn open_hip_device() -> Result<HipDevice, HipError> {
    if hip_policy() == AcceleratorPolicy::Disabled {
        return Err(HipError::Unavailable {
            detail: "HIP disabled by BITINF_HIP".to_string(),
        });
    }
    let runtime = HipDynamicRuntime::load().map_err(|detail| HipError::Unavailable {
        detail: format!("HIP dynamic loader unavailable: {detail}"),
    })?;
    let name = format!("HIP device via {}", runtime.module_path.display());
    let driver_tool = format!("libamdhip64 ({})", runtime.driver_name);
    Ok(HipDevice {
        name,
        driver_tool,
        runtime: Rc::new(runtime),
    })
}

/// Which compute unit a [`HipBackend`] call used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HipUnit {
    /// The operation ran on the HIP device.
    Hip { device: String },
    /// The operation ran on the scalar CPU fallback.
    CpuFallback { reason: String },
}

impl HipUnit {
    /// Whether this unit is a HIP device.
    pub fn is_hip(&self) -> bool {
        matches!(self, Self::Hip { .. })
    }
}

/// Result of a HIP `*_with_fallback` call.
#[derive(Debug, Clone, PartialEq)]
pub struct FallbackResult<T> {
    pub value: T,
    pub unit: HipUnit,
}

/// HIP backend with scalar CPU fallback.
///
/// [`HipBackend::open`] uses [`open_hip_device`]; when that returns a typed
/// unavailable error, the message is recorded and every operation runs the
/// scalar CPU implementation. Direct operations on an open device call the
/// dynamic C ABI launcher (libamdhip64 + compiled module image);
/// `*_with_fallback` methods retry on the CPU if a launch fails and report the
/// unit used.
#[derive(Debug, Clone)]
pub struct HipBackend {
    device: Option<HipDevice>,
    fallback_reason: String,
}

impl HipBackend {
    /// Probe HIP and select the device or the CPU fallback.
    pub fn open() -> Self {
        match open_hip_device() {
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
    pub fn unit(&self) -> HipUnit {
        match &self.device {
            Some(device) => HipUnit::Hip {
                device: device.name.clone(),
            },
            None => HipUnit::CpuFallback {
                reason: self.fallback_reason.clone(),
            },
        }
    }

    /// Whether a HIP device is open.
    pub fn is_accelerated(&self) -> bool {
        self.device.is_some()
    }

    /// The open HIP device, when one exists.
    pub fn device(&self) -> Option<&HipDevice> {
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

    /// F32 GEMV (`matrix` row-major `rows x cols`, `vector.len() == cols`).
    pub fn gemv_f32(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<Vec<f32>, HipError> {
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
    ) -> Result<Vec<f32>, HipError> {
        validate_matmul(lhs, rows, inner, rhs, cols)?;
        match &self.device {
            Some(device) => device.matmul_f32(lhs, rows, inner, rhs, cols),
            None => Ok(cpu::matmul_f32(lhs, rows, inner, rhs, cols)),
        }
    }

    /// Numerically stable F32 softmax over one finite, non-empty vector.
    pub fn softmax_f32(&self, input: &[f32]) -> Result<Vec<f32>, HipError> {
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
    ) -> Result<Vec<f32>, HipError> {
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
    ) -> Result<Vec<f32>, HipError> {
        validate_rms_norm(input, weight, eps)?;
        match &self.device {
            Some(device) => device.rms_norm_f32(input, weight, eps),
            None => Ok(cpu::rms_norm_f32(input, weight, eps)),
        }
    }

    fn fallback_outcome<T>(
        &self,
        device_result: Option<Result<T, HipError>>,
        cpu: impl FnOnce() -> T,
    ) -> FallbackResult<T> {
        match (&self.device, device_result) {
            (Some(device), Some(Ok(value))) => FallbackResult {
                value,
                unit: HipUnit::Hip {
                    device: device.name.clone(),
                },
            },
            (Some(_), Some(Err(error))) => FallbackResult {
                value: cpu(),
                unit: HipUnit::CpuFallback {
                    reason: error.to_string(),
                },
            },
            (None, _) => FallbackResult {
                value: cpu(),
                unit: HipUnit::CpuFallback {
                    reason: self.fallback_reason.clone(),
                },
            },
            (Some(_), None) => unreachable!("HIP backend must supply a device attempt"),
        }
    }

    /// F32 GEMV with CPU retry if a HIP dispatch fails.
    pub fn gemv_f32_with_fallback(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        vector: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, HipError> {
        validate_gemv(matrix, rows, cols, vector)?;
        let device_result = self
            .device
            .as_ref()
            .map(|device| device.gemv_f32(matrix, rows, cols, vector));
        Ok(self.fallback_outcome(device_result, || cpu::gemv_f32(matrix, rows, cols, vector)))
    }

    /// F32 matmul with CPU retry if a HIP dispatch fails.
    pub fn matmul_f32_with_fallback(
        &self,
        lhs: &[f32],
        rows: usize,
        inner: usize,
        rhs: &[f32],
        cols: usize,
    ) -> Result<FallbackResult<Vec<f32>>, HipError> {
        validate_matmul(lhs, rows, inner, rhs, cols)?;
        let device_result = self
            .device
            .as_ref()
            .map(|device| device.matmul_f32(lhs, rows, inner, rhs, cols));
        Ok(self.fallback_outcome(device_result, || {
            cpu::matmul_f32(lhs, rows, inner, rhs, cols)
        }))
    }

    /// Softmax with CPU retry if a HIP dispatch fails.
    pub fn softmax_f32_with_fallback(
        &self,
        input: &[f32],
    ) -> Result<FallbackResult<Vec<f32>>, HipError> {
        validate_softmax(input)?;
        let device_result = self.device.as_ref().map(|device| device.softmax_f32(input));
        Ok(self.fallback_outcome(device_result, || cpu::softmax_f32(input)))
    }

    /// Single-head attention with CPU retry if a HIP dispatch fails.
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
    ) -> Result<FallbackResult<Vec<f32>>, HipError> {
        validate_attention(query, key, value, queries, keys, head_dim, causal, scale)?;
        let device_result = self.device.as_ref().map(|device| {
            device.attention_f32(query, key, value, queries, keys, head_dim, causal, scale)
        });
        Ok(self.fallback_outcome(device_result, || {
            cpu::attention_f32(query, key, value, queries, keys, head_dim, causal, scale)
        }))
    }

    /// RMSNorm with CPU retry if a HIP dispatch fails.
    pub fn rms_norm_f32_with_fallback(
        &self,
        input: &[f32],
        weight: &[f32],
        eps: f32,
    ) -> Result<FallbackResult<Vec<f32>>, HipError> {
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
) -> Result<usize, HipError> {
    left.checked_mul(right).ok_or_else(|| {
        HipError::shape(
            operation,
            format!("{what} ({left} * {right}) overflows usize"),
        )
    })
}

fn ensure_i32_len(operation: &'static str, what: &str, len: usize) -> Result<(), HipError> {
    if len > i32::MAX as usize {
        Err(HipError::shape(
            operation,
            format!("{what} has {len} elements; kernels use 32-bit int dimensions"),
        ))
    } else {
        Ok(())
    }
}

fn reject_non_finite(operation: &'static str, label: &str, values: &[f32]) -> Result<(), HipError> {
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(HipError::invalid(
            operation,
            format!("{label} value at index {index} is not finite"),
        ));
    }
    Ok(())
}

fn validate_gemv(matrix: &[f32], rows: usize, cols: usize, vector: &[f32]) -> Result<(), HipError> {
    const OP: &str = "gemv_f32";
    if rows == 0 || cols == 0 {
        return Err(HipError::shape(
            OP,
            format!("rows and cols must be positive, got {rows} x {cols}"),
        ));
    }
    let matrix_len = checked_product(OP, "matrix rows * cols", rows, cols)?;
    if matrix.len() != matrix_len {
        return Err(HipError::shape(
            OP,
            format!(
                "matrix has {} elements, expected rows * cols = {matrix_len}",
                matrix.len()
            ),
        ));
    }
    if vector.len() != cols {
        return Err(HipError::shape(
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
) -> Result<(), HipError> {
    const OP: &str = "matmul_f32";
    if rows == 0 || inner == 0 || cols == 0 {
        return Err(HipError::shape(
            OP,
            format!("matrix dimensions must be positive, got lhs {rows} x {inner}, rhs {inner} x {cols}"),
        ));
    }
    let lhs_len = checked_product(OP, "lhs rows * inner", rows, inner)?;
    let rhs_len = checked_product(OP, "rhs inner * cols", inner, cols)?;
    let out_len = checked_product(OP, "output rows * cols", rows, cols)?;
    if lhs.len() != lhs_len {
        return Err(HipError::shape(
            OP,
            format!(
                "lhs has {} elements, expected rows * inner = {lhs_len}",
                lhs.len()
            ),
        ));
    }
    if rhs.len() != rhs_len {
        return Err(HipError::shape(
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

fn validate_softmax(input: &[f32]) -> Result<(), HipError> {
    const OP: &str = "softmax_f32";
    if input.is_empty() {
        return Err(HipError::shape(OP, "input must be non-empty"));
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
) -> Result<(), HipError> {
    const OP: &str = "attention_f32";
    if queries == 0 || keys == 0 || head_dim == 0 {
        return Err(HipError::shape(
            OP,
            format!("queries, keys, and head_dim must be positive, got queries={queries}, keys={keys}, head_dim={head_dim}"),
        ));
    }
    if causal && queries > keys {
        return Err(HipError::shape(
            OP,
            format!("causal attention needs queries <= keys, got {queries} > {keys}"),
        ));
    }
    let query_len = checked_product(OP, "query queries * head_dim", queries, head_dim)?;
    let key_len = checked_product(OP, "key keys * head_dim", keys, head_dim)?;
    let value_len = checked_product(OP, "value keys * head_dim", keys, head_dim)?;
    let scores_len = checked_product(OP, "scores queries * keys", queries, keys)?;
    if query.len() != query_len {
        return Err(HipError::shape(
            OP,
            format!(
                "query has {} elements, expected queries * head_dim = {query_len}",
                query.len()
            ),
        ));
    }
    if key.len() != key_len {
        return Err(HipError::shape(
            OP,
            format!(
                "key has {} elements, expected keys * head_dim = {key_len}",
                key.len()
            ),
        ));
    }
    if value.len() != value_len {
        return Err(HipError::shape(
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
        return Err(HipError::invalid(
            OP,
            format!("scale must be finite and positive, got {scale}"),
        ));
    }
    reject_non_finite(OP, "query", query)?;
    reject_non_finite(OP, "key", key)?;
    reject_non_finite(OP, "value", value)?;
    Ok(())
}

fn validate_rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Result<(), HipError> {
    const OP: &str = "rms_norm_f32";
    if input.is_empty() || weight.is_empty() {
        return Err(HipError::shape(OP, "input and weight must be non-empty"));
    }
    if input.len() != weight.len() {
        return Err(HipError::shape(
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
        return Err(HipError::invalid(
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
            hip_policy(),
            AcceleratorPolicy::parse(std::env::var("BITINF_HIP").ok().as_deref())
        );
    }

    #[test]
    fn probe_and_open_device_report_typed_unavailable() {
        let probe = probe_hip();
        println!("hip probe: {probe:?}");
        assert_eq!(probe.compile_feature, HIP_FEATURE_ENABLED);
        assert_eq!(
            probe.execution_available,
            probe.toolchain_ready && HIP_DRIVER_BINDING_LINKED
        );
        assert!(!probe.execution_available);
        assert!(!probe.detail.is_empty());
        let error = open_hip_device().expect_err("HIP launch binding is not linked");
        assert!(matches!(error, HipError::Unavailable { .. }));
        assert!(error.to_string().contains("HIP"));
    }

    #[test]
    fn kernel_source_lists_core_ops() {
        assert!(HIP_KERNEL_SOURCE.contains("#include <hip/hip_runtime.h>"));
        for name in HIP_KERNEL_NAMES {
            assert!(
                HIP_KERNEL_SOURCE.contains(&format!("extern \"C\" __global__ void {name}(")),
                "missing kernel {name}"
            );
        }
        assert_eq!(HIP_KERNEL_NAMES.len(), 6);
        assert!(HIP_KERNEL_SOURCE.contains("bi_gemv_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("bi_matmul_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("bi_softmax_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("bi_attention_scores_softmax_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("bi_attention_weighted_sum_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("bi_rmsnorm_f32"));
        for symbol in HIP_LAUNCHER_SYMBOLS {
            assert!(
                HIP_KERNEL_SOURCE.contains(symbol),
                "missing HIP launcher symbol {symbol}"
            );
        }
        assert!(HIP_KERNEL_SOURCE.contains("bi_hip_load_module"));
        assert!(HIP_KERNEL_SOURCE.contains("hipModuleLoadData"));
        assert!(HIP_KERNEL_SOURCE.contains("hipModuleLaunchKernel"));
    }

    #[test]
    fn backend_open_falls_back_to_cpu_and_ops_match_reference() {
        let backend = HipBackend::open();
        assert!(!backend.is_accelerated());
        assert!(!backend.unit().is_hip());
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
        assert!(matches!(result.unit, HipUnit::CpuFallback { .. }));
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
        assert!(matches!(result.unit, HipUnit::CpuFallback { .. }));
        assert_close(&result.value, &expected, 1e-6, 1e-6);

        let input = seeded(0xc005, 65);
        let expected = ref_softmax(&input);
        let actual = backend.softmax_f32(&input).unwrap();
        assert_close(&actual, &expected, 1e-6, 1e-6);
        let result = backend.softmax_f32_with_fallback(&input).unwrap();
        assert!(matches!(result.unit, HipUnit::CpuFallback { .. }));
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
            assert!(matches!(result.unit, HipUnit::CpuFallback { .. }));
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
        assert!(matches!(result.unit, HipUnit::CpuFallback { .. }));
        assert_close(&result.value, &expected, 1e-6, 1e-6);
    }

    #[test]
    fn forced_cpu_backend_keeps_reason() {
        let backend = HipBackend::cpu("forced-cpu-test");
        assert!(!backend.is_accelerated());
        assert!(backend.device().is_none());
        assert_eq!(backend.fallback_reason(), Some("forced-cpu-test"));
        assert_eq!(
            backend.unit(),
            HipUnit::CpuFallback {
                reason: "forced-cpu-test".to_string()
            }
        );
        let result = backend.softmax_f32_with_fallback(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(
            result.unit,
            HipUnit::CpuFallback {
                reason: "forced-cpu-test".to_string()
            }
        );
    }

    #[test]
    fn invalid_inputs_are_typed_errors() {
        let backend = HipBackend::open();
        assert!(matches!(
            backend.gemv_f32(&[], 0, 4, &[]),
            Err(HipError::Shape {
                operation: "gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.gemv_f32(&[0.0; 6], 2, 3, &[1.0; 2]),
            Err(HipError::Shape {
                operation: "gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.gemv_f32(&[], usize::MAX, 2, &[]),
            Err(HipError::Shape {
                operation: "gemv_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.matmul_f32(&[0.0; 6], 2, 3, &[0.0; 6], 3),
            Err(HipError::Shape {
                operation: "matmul_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.softmax_f32(&[]),
            Err(HipError::Shape {
                operation: "softmax_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.softmax_f32(&[0.0, f32::NAN]),
            Err(HipError::InvalidArgument {
                operation: "softmax_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_f32(&[0.0; 12], &[0.0; 4], &[0.0; 4], 3, 2, 2, true, 1.0),
            Err(HipError::Shape {
                operation: "attention_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.attention_f32(&[0.0; 4], &[0.0; 4], &[0.0; 4], 2, 2, 2, false, 0.0),
            Err(HipError::InvalidArgument {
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
            Err(HipError::InvalidArgument {
                operation: "attention_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.rms_norm_f32(&[1.0, 2.0], &[1.0], 1e-5),
            Err(HipError::Shape {
                operation: "rms_norm_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.rms_norm_f32(&[1.0, 2.0], &[1.0, 1.0], 0.0),
            Err(HipError::InvalidArgument {
                operation: "rms_norm_f32",
                ..
            })
        ));
        assert!(matches!(
            backend.rms_norm_f32(&[f32::INFINITY], &[1.0], 1e-5),
            Err(HipError::InvalidArgument {
                operation: "rms_norm_f32",
                ..
            })
        ));
    }

    #[test]
    fn dynamic_loader_unavailable_is_typed_and_cpu_fallback_holds() {
        const { assert!(HIP_DRIVER_BINDING_LINKED) };
        let error = open_hip_device()
            .expect_err("HIP dynamic loader must report no GPU/toolkit on this host");
        let detail = match error {
            HipError::Unavailable { detail } => detail,
            other => panic!("expected HipError::Unavailable, got {other:?}"),
        };
        assert!(detail.contains("HIP"), "detail: {detail}");
        assert!(
            detail.contains("libamdhip64") || detail.contains("BITINF_HIP"),
            "detail should mention driver discovery: {detail}"
        );
        println!("hip dynamic loader unavailable detail: {detail}");
        let backend = HipBackend::open();
        assert!(!backend.is_accelerated());
        let fallback = backend.softmax_f32_with_fallback(&[1.0, 2.0, 3.0]).unwrap();
        assert!(matches!(fallback.unit, HipUnit::CpuFallback { .. }));
        assert_close(&fallback.value, &ref_softmax(&[1.0, 2.0, 3.0]), 1e-6, 1e-6);
        for symbol in HIP_LAUNCHER_SYMBOLS {
            assert!(HIP_KERNEL_SOURCE.contains(symbol));
        }
    }

    #[cfg(unix)]
    #[test]
    fn path_discovery_prefers_env_then_candidates() {
        let chosen = choose_existing_file(
            "BITINF_TEST_PATH",
            Some("/custom/hip_launcher.so"),
            &["fallback.so"],
            |path| path == Path::new("/custom/hip_launcher.so"),
        )
        .unwrap();
        assert_eq!(chosen, PathBuf::from("/custom/hip_launcher.so"));

        let error = choose_existing_file(
            "BITINF_TEST_PATH",
            Some("/missing/hip_launcher.so"),
            &["fallback.so"],
            |path| path == Path::new("fallback.so"),
        )
        .unwrap_err();
        assert!(error.contains("BITINF_TEST_PATH=/missing/hip_launcher.so"));
        assert!(error.contains("does not exist"));

        let fallback = choose_existing_file(
            "BITINF_TEST_PATH",
            None,
            &["first.so", "second.so"],
            |path| path == Path::new("second.so"),
        )
        .unwrap();
        assert_eq!(fallback, PathBuf::from("second.so"));
        let fallback = choose_existing_file("BITINF_TEST_PATH", None, &["first.so"], |path| {
            path == Path::new("first.so")
        })
        .unwrap();
        assert_eq!(fallback, PathBuf::from("first.so"));
        let missing =
            choose_existing_file("BITINF_TEST_PATH", None, &["first.so"], |_| false).unwrap_err();
        assert!(missing.contains("BITINF_TEST_PATH") && missing.contains("first.so"));
        println!("hip path discovery test: env override / candidate fallback / missing verified");
    }

    #[test]
    fn module_image_preparation_keeps_hsaco_raw_and_rejects_empty() {
        let hsaco = b"\x7fELFhsaco".to_vec();
        assert_eq!(prepare_module_image(hsaco.clone(), false).unwrap(), hsaco);
        let text = b".amd_hsa".to_vec();
        assert_eq!(prepare_module_image(text.clone(), false).unwrap(), text);
        assert!(prepare_module_image(Vec::new(), false).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn missing_library_override_reports_dlopen_failure() {
        let error = match open_named_library_with_override(
            Some("__bitinf_missing_hip_runtime__"),
            &["libamdhip64.so"],
        ) {
            Ok(_) => panic!("missing library override unexpectedly opened"),
            Err(error) => error,
        };
        assert!(error.contains("__bitinf_missing_hip_runtime__"));
        assert!(error.contains("dlopen"));
    }
}
