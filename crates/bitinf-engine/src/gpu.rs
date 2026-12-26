//! Backend abstraction for BitInf compute.
//!
//! This module defines the shape of a compute backend ([`ComputeBackend`]), the
//! device/backend metadata ([`BackendKind`], [`Device`], [`BackendInfo`]) and the
//! capability probe reports ([`CapabilityReport`]). Only the CPU backend is
//! implemented; it delegates every operation to the crate's existing scalar
//! reference code in [`crate::tensors`] and [`crate::forward`].
//!
//! # Status: no GPU kernels
//!
//! CUDA, HIP, SYCL and Metal exist here only as *typed unavailable backends* and
//! as compile-time capability probe stubs. Nothing in this module allocates GPU
//! memory, loads a driver, compiles a shader or launches a kernel. A probe never
//! reports `available = true` for a GPU backend, even when a Cargo feature such as
//! `cuda` or `metal` is enabled: the feature check only records what was requested
//! at compile time and the detail string says that only a probe stub is present.
//!
//! # Backend selection
//!
//! [`select_backend`] resolves a requested [`BackendKind`]. The CPU is always
//! available. Any GPU request that cannot be opened falls back to the CPU and
//! records the reason in [`BackendSelection::fallback_reason`]; callers that need
//! to observe an error instead of a fallback use [`open_backend`] directly and get
//! [`BackendError::Unavailable`].
//!
//! # Roadmap
//!
//! 1. Host/device buffer type plus explicit upload/download; keep tensor layout
//!    and dtype rules shared with [`crate::tensors`].
//! 2. One backend at a time behind the same trait, starting with deterministic
//!    F32 GEMM/GEMV (CUDA first, then Metal), checked against the CPU reference
//!    outputs in this file's tests on real hardware.
//! 3. Quantized GEMV/dequantization kernels per dtype, with the same
//!    block-decoding contract as [`crate::tensors::dequantize_block`].
//! 4. Softmax, RMSNorm and RoPE, then fused attention (GQA + KV cache); each new
//!    kernel adds a CPU-vs-device parity test at a documented tolerance.
//! 5. Device-side stream/event control and only then changes to [`BackendInfo`] and
//!    the capability probes so they report real devices. Until a step lands, the
//!    probe stubs in this module remain the source of truth.
#![allow(unexpected_cfgs)]

use crate::forward::{self, Matrix, Rope};
use crate::tensors::{self, Tensor, TensorError};
use std::fmt;
use std::str::FromStr;

/// The families of compute backend BitInf knows how to name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Cpu,
    Cuda,
    Hip,
    Sycl,
    Metal,
}

impl BackendKind {
    /// All backend kinds in selection order for diagnostics/tests.
    pub const ALL: [BackendKind; 5] = [
        BackendKind::Cpu,
        BackendKind::Cuda,
        BackendKind::Hip,
        BackendKind::Sycl,
        BackendKind::Metal,
    ];

    /// Stable lowercase identifier used in configuration and error messages.
    pub fn as_str(self) -> &'static str {
        match self {
            BackendKind::Cpu => "cpu",
            BackendKind::Cuda => "cuda",
            BackendKind::Hip => "hip",
            BackendKind::Sycl => "sycl",
            BackendKind::Metal => "metal",
        }
    }

    /// Whether this module currently contains an executable implementation for
    /// the kind. Only the CPU is implemented; GPU kinds are stubs.
    pub fn is_implemented(self) -> bool {
        matches!(self, BackendKind::Cpu)
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned for an unrecognized backend name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseBackendKindError {
    input: String,
}

impl fmt::Display for ParseBackendKindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unknown backend `{}` (expected cpu, cuda, hip, sycl or metal)",
            self.input
        )
    }
}

impl std::error::Error for ParseBackendKindError {}

impl FromStr for BackendKind {
    type Err = ParseBackendKindError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let normalized = input.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "cpu" => Ok(BackendKind::Cpu),
            "cuda" => Ok(BackendKind::Cuda),
            "hip" => Ok(BackendKind::Hip),
            "sycl" => Ok(BackendKind::Sycl),
            "metal" => Ok(BackendKind::Metal),
            _ => Err(ParseBackendKindError {
                input: input.to_string(),
            }),
        }
    }
}

/// A concrete device address within a backend kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    pub kind: BackendKind,
    pub index: usize,
    pub name: String,
}

impl Device {
    /// The single logical CPU device.
    pub fn cpu() -> Self {
        Self {
            kind: BackendKind::Cpu,
            index: 0,
            name: "cpu".to_string(),
        }
    }
}

/// Descriptive metadata for a backend. `available` is true only when operations
/// on the backend can actually execute in this build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendInfo {
    pub kind: BackendKind,
    pub name: String,
    pub available: bool,
    pub devices: Vec<Device>,
    pub detail: String,
}

impl BackendInfo {
    fn cpu() -> Self {
        Self {
            kind: BackendKind::Cpu,
            name: "bitinf-engine cpu (scalar reference)".to_string(),
            available: true,
            devices: vec![Device::cpu()],
            detail: "deterministic scalar reference; delegates to crate::tensors and \
                     crate::forward; no GPU kernels"
                .to_string(),
        }
    }

    fn from_report(report: &CapabilityReport) -> Self {
        Self {
            kind: report.kind,
            name: format!("bitinf-engine {} (probe stub)", report.kind),
            available: report.available,
            devices: Vec::new(),
            detail: report.detail.clone(),
        }
    }
}

/// Compile-time capability probe result. It reports what this build knows about a
/// backend kind; it never claims a kernel implementation exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityReport {
    pub kind: BackendKind,
    /// Whether the corresponding Cargo feature was enabled at compile time.
    /// Always true for the CPU.
    pub feature_enabled: bool,
    /// Whether operations can execute. False for every GPU kind in this build.
    pub available: bool,
    /// Number of devices discovered. Zero for every GPU kind (probe stub).
    pub device_count: usize,
    /// Whether device kernels are compiled into this build. False for every GPU
    /// kind; the feature flag alone does not provide kernels.
    pub kernel_implementation: bool,
    pub detail: String,
}

const CUDA_FEATURE_ENABLED: bool = cfg!(feature = "cuda");
const HIP_FEATURE_ENABLED: bool = cfg!(feature = "hip");
const SYCL_FEATURE_ENABLED: bool = cfg!(feature = "sycl");
const METAL_FEATURE_ENABLED: bool = cfg!(feature = "metal");

fn stub_report(kind: BackendKind, feature_enabled: bool, feature_name: &str) -> CapabilityReport {
    let detail = if feature_enabled {
        format!(
            "feature `{feature_name}` is enabled at compile time, but this build contains \
             only a probe stub: no driver/runtime binding, device discovery call or kernel \
             implementation exists for {kind}"
        )
    } else {
        format!(
            "built without the `{feature_name}` feature; no driver/runtime binding, device \
             discovery call or kernel implementation exists for {kind}"
        )
    };
    CapabilityReport {
        kind,
        feature_enabled,
        available: false,
        device_count: 0,
        kernel_implementation: false,
        detail,
    }
}

/// Probe CUDA capability at compile time. Stub: always unavailable.
pub fn probe_cuda() -> CapabilityReport {
    stub_report(BackendKind::Cuda, CUDA_FEATURE_ENABLED, "cuda")
}

/// Probe HIP capability at compile time. Stub: always unavailable.
pub fn probe_hip() -> CapabilityReport {
    stub_report(BackendKind::Hip, HIP_FEATURE_ENABLED, "hip")
}

/// Probe SYCL capability at compile time. Stub: always unavailable.
pub fn probe_sycl() -> CapabilityReport {
    stub_report(BackendKind::Sycl, SYCL_FEATURE_ENABLED, "sycl")
}

/// Probe Metal capability at compile time. Stub: always unavailable.
pub fn probe_metal() -> CapabilityReport {
    stub_report(BackendKind::Metal, METAL_FEATURE_ENABLED, "metal")
}

/// Probe any backend kind. The CPU probe reflects the implemented scalar backend;
/// every GPU probe is a compile-time stub that reports unavailable.
pub fn probe(kind: BackendKind) -> CapabilityReport {
    match kind {
        BackendKind::Cpu => CapabilityReport {
            kind,
            feature_enabled: true,
            available: true,
            device_count: 1,
            kernel_implementation: true,
            detail: "scalar CPU implementation delegating to crate::tensors and crate::forward"
                .to_string(),
        },
        BackendKind::Cuda => probe_cuda(),
        BackendKind::Hip => probe_hip(),
        BackendKind::Sycl => probe_sycl(),
        BackendKind::Metal => probe_metal(),
    }
}

/// Probe every known backend kind.
pub fn probe_all() -> Vec<CapabilityReport> {
    BackendKind::ALL.into_iter().map(probe).collect()
}

/// Failure of a backend operation.
#[derive(Debug)]
pub enum BackendError {
    /// The requested backend has no device or kernel implementation in this
    /// build. The message is suitable for logs; `operation` names the call.
    Unavailable {
        kind: BackendKind,
        operation: &'static str,
        detail: String,
    },
    /// The CPU reference layer rejected the tensor inputs.
    Tensor {
        operation: &'static str,
        source: TensorError,
    },
    /// The CPU reference layer rejected the vector/matrix inputs.
    Forward {
        operation: &'static str,
        source: forward::ForwardError,
    },
}

impl BackendError {
    /// The backend kind that produced the error, when known.
    pub fn unavailable_kind(&self) -> Option<BackendKind> {
        match self {
            BackendError::Unavailable { kind, .. } => Some(*kind),
            _ => None,
        }
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendError::Unavailable {
                kind,
                operation,
                detail,
            } => write!(f, "backend {kind} unavailable for {operation}: {detail}"),
            BackendError::Tensor { operation, source } => {
                write!(f, "backend operation {operation} failed: {source}")
            }
            BackendError::Forward { operation, source } => {
                write!(f, "backend operation {operation} failed: {source}")
            }
        }
    }
}

impl std::error::Error for BackendError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            BackendError::Unavailable { .. } => None,
            BackendError::Tensor { source, .. } => Some(source),
            BackendError::Forward { source, .. } => Some(source),
        }
    }
}

/// Core compute operations a backend exposes.
///
/// Implementations must not silently change numerical semantics: the CPU backend
/// mirrors [`crate::tensors::gemm`], [`crate::tensors::gemv`],
/// [`crate::forward::softmax`], [`crate::forward::rms_norm`],
/// [`crate::forward::Rope::apply_heads`] and
/// [`crate::forward::scaled_dot_product_attention`]. GPU backends are expected to
/// document their tolerance against these reference results before being marked
/// available.
pub trait ComputeBackend {
    /// Static metadata for the backend.
    fn info(&self) -> &BackendInfo;

    /// The device operations run on, or `None` when no device exists.
    fn device(&self) -> Option<&Device> {
        self.info().devices.first()
    }

    /// Matrix-matrix product; shapes and dtypes follow [`crate::tensors::gemm`].
    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, BackendError>;

    /// Matrix-vector product; quantized matrices are decoded row by row as in
    /// [`crate::tensors::gemv`].
    fn gemv(&self, matrix: &Tensor, vector: &[f32]) -> Result<Vec<f32>, BackendError>;

    /// Decode a tensor to row-major F32 values.
    fn dequantize(&self, tensor: &Tensor) -> Result<Vec<f32>, BackendError>;

    /// Numerically stable softmax over one non-empty vector.
    fn softmax(&self, input: &[f32]) -> Result<Vec<f32>, BackendError>;

    /// RMSNorm over one vector.
    fn rms_norm(&self, input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, BackendError>;

    /// Apply RoPE to `num_heads` contiguous heads at a single `position`.
    fn rope(
        &self,
        rope: &Rope,
        input: &mut [f32],
        num_heads: usize,
        position: usize,
    ) -> Result<(), BackendError>;

    /// Single-head scaled dot-product attention over dense matrices.
    fn attention(
        &self,
        query: &Matrix,
        key: &Matrix,
        value: &Matrix,
        causal: bool,
    ) -> Result<Matrix, BackendError>;
}

/// The CPU backend: a deterministic, single-threaded scalar reference that
/// delegates to [`crate::tensors`] and [`crate::forward`].
#[derive(Debug, Clone)]
pub struct CpuBackend {
    info: BackendInfo,
}

impl CpuBackend {
    pub fn new() -> Self {
        Self {
            info: BackendInfo::cpu(),
        }
    }

    /// The CPU's info; identical to what `info()` returns.
    pub fn cpu_info() -> BackendInfo {
        BackendInfo::cpu()
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

fn tensor_err(operation: &'static str, source: TensorError) -> BackendError {
    BackendError::Tensor { operation, source }
}

fn forward_err(operation: &'static str, source: forward::ForwardError) -> BackendError {
    BackendError::Forward { operation, source }
}

impl ComputeBackend for CpuBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, BackendError> {
        tensors::gemm(lhs, rhs).map_err(|error| tensor_err("matmul", error))
    }

    fn gemv(&self, matrix: &Tensor, vector: &[f32]) -> Result<Vec<f32>, BackendError> {
        tensors::gemv(matrix, vector)
            .map(|buffer| buffer.into_vec())
            .map_err(|error| tensor_err("gemv", error))
    }

    fn dequantize(&self, tensor: &Tensor) -> Result<Vec<f32>, BackendError> {
        tensor
            .dequantize_to_f32()
            .map(|buffer| buffer.into_vec())
            .map_err(|error| tensor_err("dequantize", error))
    }

    fn softmax(&self, input: &[f32]) -> Result<Vec<f32>, BackendError> {
        forward::softmax(input).map_err(|error| forward_err("softmax", error))
    }

    fn rms_norm(&self, input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, BackendError> {
        forward::rms_norm(input, weight, eps).map_err(|error| forward_err("rms_norm", error))
    }

    fn rope(
        &self,
        rope: &Rope,
        input: &mut [f32],
        num_heads: usize,
        position: usize,
    ) -> Result<(), BackendError> {
        rope.apply_heads(input, num_heads, position)
            .map_err(|error| forward_err("rope", error))
    }

    fn attention(
        &self,
        query: &Matrix,
        key: &Matrix,
        value: &Matrix,
        causal: bool,
    ) -> Result<Matrix, BackendError> {
        forward::scaled_dot_product_attention(query, key, value, causal)
            .map_err(|error| forward_err("attention", error))
    }
}

/// A GPU backend kind with no device or kernel implementation in this build.
///
/// Every operation fails with [`BackendError::Unavailable`] and carries the
/// backend kind plus the probe's explanation. Construction never touches a
/// driver or device.
#[derive(Debug, Clone)]
pub struct UnavailableBackend {
    kind: BackendKind,
    info: BackendInfo,
}

impl UnavailableBackend {
    /// Build an unavailable backend for a GPU kind. The CPU kind is not accepted;
    /// it returns a typed error instead of pretending the CPU is unavailable.
    pub fn new(kind: BackendKind) -> Result<Self, BackendError> {
        if kind.is_implemented() {
            return Err(BackendError::Unavailable {
                kind: BackendKind::Cpu,
                operation: "UnavailableBackend::new",
                detail: "backend cpu has an implementation; construct CpuBackend instead"
                    .to_string(),
            });
        }
        let report = probe(kind);
        Ok(Self {
            kind,
            info: BackendInfo::from_report(&report),
        })
    }

    fn unavailable(&self, operation: &'static str) -> BackendError {
        BackendError::Unavailable {
            kind: self.kind,
            operation,
            detail: self.info.detail.clone(),
        }
    }
}

impl ComputeBackend for UnavailableBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn device(&self) -> Option<&Device> {
        None
    }

    fn matmul(&self, _lhs: &Tensor, _rhs: &Tensor) -> Result<Tensor, BackendError> {
        Err(self.unavailable("matmul"))
    }

    fn gemv(&self, _matrix: &Tensor, _vector: &[f32]) -> Result<Vec<f32>, BackendError> {
        Err(self.unavailable("gemv"))
    }

    fn dequantize(&self, _tensor: &Tensor) -> Result<Vec<f32>, BackendError> {
        Err(self.unavailable("dequantize"))
    }

    fn softmax(&self, _input: &[f32]) -> Result<Vec<f32>, BackendError> {
        Err(self.unavailable("softmax"))
    }

    fn rms_norm(
        &self,
        _input: &[f32],
        _weight: &[f32],
        _eps: f32,
    ) -> Result<Vec<f32>, BackendError> {
        Err(self.unavailable("rms_norm"))
    }

    fn rope(
        &self,
        _rope: &Rope,
        _input: &mut [f32],
        _num_heads: usize,
        _position: usize,
    ) -> Result<(), BackendError> {
        Err(self.unavailable("rope"))
    }

    fn attention(
        &self,
        _query: &Matrix,
        _key: &Matrix,
        _value: &Matrix,
        _causal: bool,
    ) -> Result<Matrix, BackendError> {
        Err(self.unavailable("attention"))
    }
}

/// Open a backend without any fallback.
///
/// `Cpu` always succeeds. Each GPU kind currently fails with
/// [`BackendError::Unavailable`]; the error detail comes from its capability
/// probe.
pub fn open_backend(kind: BackendKind) -> Result<Box<dyn ComputeBackend>, BackendError> {
    match kind {
        BackendKind::Cpu => Ok(Box::new(CpuBackend::new())),
        other => {
            let backend = UnavailableBackend::new(other)?;
            Err(backend.unavailable("open"))
        }
    }
}

/// Outcome of resolving a requested backend, including any fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendSelection {
    /// The kind the caller asked for.
    pub requested: BackendKind,
    /// The kind actually running.
    pub active: BackendKind,
    /// Set when `active != requested`, with the reason the request could not run.
    pub fallback_reason: Option<String>,
}

impl BackendSelection {
    pub fn used_fallback(&self) -> bool {
        self.fallback_reason.is_some()
    }
}

/// A resolved backend and the selection record that explains it.
pub struct ResolvedBackend {
    pub backend: Box<dyn ComputeBackend>,
    pub selection: BackendSelection,
}

/// Resolve a requested backend, falling back to the CPU when the request cannot
/// be opened. The CPU is always the final fallback and is available in every
/// build, so this function never fails; inspect [`BackendSelection`] to see
/// whether a fallback occurred.
pub fn select_backend(requested: BackendKind) -> ResolvedBackend {
    match open_backend(requested) {
        Ok(backend) => ResolvedBackend {
            backend,
            selection: BackendSelection {
                requested,
                active: requested,
                fallback_reason: None,
            },
        },
        Err(error) => ResolvedBackend {
            backend: Box::new(CpuBackend::new()),
            selection: BackendSelection {
                requested,
                active: BackendKind::Cpu,
                fallback_reason: Some(error.to_string()),
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensors::Tensor;

    fn cpu() -> CpuBackend {
        CpuBackend::new()
    }

    fn unavailable(kind: BackendKind) -> UnavailableBackend {
        UnavailableBackend::new(kind).expect("GPU kind constructs an unavailable backend")
    }

    #[test]
    fn backend_kind_round_trips_through_str() {
        for kind in BackendKind::ALL {
            assert_eq!(kind.as_str().parse::<BackendKind>().unwrap(), kind);
            assert_eq!(kind.to_string(), kind.as_str());
        }
        assert!("rocm".parse::<BackendKind>().is_err());
        assert!(!BackendKind::Cuda.is_implemented());
        assert!(BackendKind::Cpu.is_implemented());
    }

    #[test]
    fn cpu_probe_reports_reference_backend() {
        let report = probe(BackendKind::Cpu);
        assert!(report.available);
        assert!(report.feature_enabled);
        assert!(report.kernel_implementation);
        assert_eq!(report.device_count, 1);
        let reports = probe_all();
        assert_eq!(reports.len(), BackendKind::ALL.len());
    }

    #[test]
    fn gpu_probes_never_claim_kernels_or_devices() {
        for kind in [
            BackendKind::Cuda,
            BackendKind::Hip,
            BackendKind::Sycl,
            BackendKind::Metal,
        ] {
            let report = probe(kind);
            assert_eq!(report.kind, kind);
            assert!(!report.available, "{kind} probe claimed availability");
            assert!(
                !report.kernel_implementation,
                "{kind} probe claimed kernels"
            );
            assert_eq!(report.device_count, 0);
            assert!(
                report.detail.contains("kernel"),
                "detail: {}",
                report.detail
            );
        }
    }

    #[test]
    fn cpu_info_has_one_cpu_device() {
        let info = cpu().info().clone();
        assert_eq!(info.kind, BackendKind::Cpu);
        assert!(info.available);
        assert_eq!(info.devices, vec![Device::cpu()]);
        assert_eq!(cpu().device(), Some(&Device::cpu()));
    }

    #[test]
    fn cpu_matmul_is_deterministic_and_matches_raw_values() {
        let lhs = Tensor::from_f32([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let rhs = Tensor::from_f32([3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let first = cpu().matmul(&lhs, &rhs).unwrap();
        let second = cpu().matmul(&lhs, &rhs).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.shape(), &[2, 2]);
        assert_eq!(
            first.dequantize_to_f32().unwrap().as_slice(),
            &[58.0, 64.0, 139.0, 154.0]
        );
        // Same bits as the crate reference.
        let reference = tensors::gemm(&lhs, &rhs).unwrap();
        assert_eq!(first.data(), reference.data());
    }

    #[test]
    fn cpu_matmul_reports_shape_errors() {
        let lhs = Tensor::from_f32([2, 3], vec![0.0; 6]).unwrap();
        let rhs = Tensor::from_f32([2, 2], vec![0.0; 4]).unwrap();
        match cpu().matmul(&lhs, &rhs) {
            Err(BackendError::Tensor { operation, source }) => {
                assert_eq!(operation, "matmul");
                assert!(matches!(source, TensorError::DimensionMismatch { .. }));
            }
            other => panic!("expected typed tensor error, got {other:?}"),
        }
    }

    #[test]
    fn cpu_gemv_and_dequantize_match_tensor_reference() {
        let matrix = Tensor::from_f32([2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let vector = [0.5, -1.0, 2.0];
        let got = cpu().gemv(&matrix, &vector).unwrap();
        let expected = tensors::gemv(&matrix, &vector).unwrap().into_vec();
        assert_eq!(got, expected);
        assert_eq!(got, vec![4.5, 9.0]);
        assert_eq!(cpu().gemv(&matrix, &vector).unwrap(), got);

        let decoded = cpu().dequantize(&matrix).unwrap();
        assert_eq!(decoded, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(decoded, matrix.dequantize_to_f32().unwrap().into_vec());
    }

    #[test]
    fn cpu_softmax_and_rms_norm_match_forward_reference() {
        let input = [0.25, -1.0, 2.0, 0.5];
        let softmax = cpu().softmax(&input).unwrap();
        assert_eq!(softmax, forward::softmax(&input).unwrap());
        assert!((softmax.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert_eq!(cpu().softmax(&input).unwrap(), softmax);

        let weight = [1.0, 0.5, 2.0, 1.5];
        let normalized = cpu().rms_norm(&input, &weight, 1e-5).unwrap();
        assert_eq!(
            normalized,
            forward::rms_norm(&input, &weight, 1e-5).unwrap()
        );
        assert_eq!(cpu().rms_norm(&input, &weight, 1e-5).unwrap(), normalized);

        match cpu().softmax(&[]) {
            Err(BackendError::Forward { operation, .. }) => assert_eq!(operation, "softmax"),
            other => panic!("expected typed forward error, got {other:?}"),
        }
    }

    #[test]
    fn cpu_rope_and_attention_match_forward_reference() {
        let rope = Rope::new(4, 4, 10_000.0).unwrap();
        let original = [0.1, -0.2, 0.3, 0.4, 0.5, 0.6, -0.7, 0.8];
        let mut through_backend = original;
        let mut direct = original;
        cpu().rope(&rope, &mut through_backend, 2, 3).unwrap();
        rope.apply_heads(&mut direct, 2, 3).unwrap();
        assert_eq!(through_backend, direct);
        let mut again = original;
        cpu().rope(&rope, &mut again, 2, 3).unwrap();
        assert_eq!(again, through_backend);

        let query = Matrix::new(1, 2, vec![0.5, -0.25]).unwrap();
        let key = Matrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
        let value = Matrix::new(2, 2, vec![0.2, 0.4, -0.6, 0.8]).unwrap();
        for causal in [false, true] {
            let got = cpu().attention(&query, &key, &value, causal).unwrap();
            let expected =
                forward::scaled_dot_product_attention(&query, &key, &value, causal).unwrap();
            assert_eq!(got, expected);
            assert_eq!(cpu().attention(&query, &key, &value, causal).unwrap(), got);
        }
    }

    #[test]
    fn unavailable_backends_reject_every_operation_with_their_kind() {
        let lhs = Tensor::from_f32([1, 1], vec![1.0]).unwrap();
        let rhs = Tensor::from_f32([1, 1], vec![2.0]).unwrap();
        let matrix = Matrix::new(1, 1, vec![1.0]).unwrap();
        let rope = Rope::new(2, 2, 10_000.0).unwrap();

        for kind in [
            BackendKind::Cuda,
            BackendKind::Hip,
            BackendKind::Sycl,
            BackendKind::Metal,
        ] {
            let backend = unavailable(kind);
            assert_eq!(backend.info().kind, kind);
            assert!(!backend.info().available);
            assert!(backend.info().devices.is_empty());
            assert_eq!(backend.device(), None);
            assert_eq!(unavailable(kind).info().detail, probe(kind).detail);

            let checks: [(&'static str, Result<(), BackendError>); 7] = [
                ("matmul", backend.matmul(&lhs, &rhs).map(|_| ())),
                ("gemv", backend.gemv(&lhs, &[1.0]).map(|_| ())),
                ("dequantize", backend.dequantize(&lhs).map(|_| ())),
                ("softmax", backend.softmax(&[1.0]).map(|_| ())),
                (
                    "rms_norm",
                    backend.rms_norm(&[1.0], &[1.0], 1e-5).map(|_| ()),
                ),
                ("rope", backend.rope(&rope, &mut [0.0; 2], 1, 0)),
                (
                    "attention",
                    backend
                        .attention(&matrix, &matrix, &matrix, false)
                        .map(|_| ()),
                ),
            ];
            for (operation, result) in checks {
                match result {
                    Err(BackendError::Unavailable {
                        kind: error_kind,
                        operation: error_operation,
                        detail,
                    }) => {
                        assert_eq!(error_kind, kind);
                        assert_eq!(error_operation, operation);
                        assert!(!detail.is_empty());
                    }
                    other => panic!("{kind} {operation}: expected Unavailable, got {other:?}"),
                }
            }
        }
        assert!(matches!(
            UnavailableBackend::new(BackendKind::Cpu),
            Err(BackendError::Unavailable {
                kind: BackendKind::Cpu,
                ..
            })
        ));
    }

    #[test]
    fn open_backend_succeeds_only_for_cpu() {
        let backend = open_backend(BackendKind::Cpu).unwrap();
        assert_eq!(backend.info().kind, BackendKind::Cpu);
        assert_eq!(
            open_backend(BackendKind::Cpu)
                .unwrap()
                .gemv(&Tensor::from_f32([1, 1], vec![3.0]).unwrap(), &[2.0])
                .unwrap(),
            vec![6.0]
        );

        for kind in [
            BackendKind::Cuda,
            BackendKind::Hip,
            BackendKind::Sycl,
            BackendKind::Metal,
        ] {
            match open_backend(kind) {
                Err(BackendError::Unavailable {
                    kind: error_kind,
                    operation: "open",
                    detail,
                }) => {
                    assert_eq!(error_kind, kind);
                    assert!(detail.contains(kind.as_str()));
                }
                Err(other) => panic!("{kind}: unexpected error variant {other:?}"),
                Ok(_) => panic!("{kind}: opened a backend with no implementation"),
            }
        }
    }

    #[test]
    fn selection_uses_cpu_directly_when_requested() {
        let resolved = select_backend(BackendKind::Cpu);
        assert_eq!(resolved.selection.requested, BackendKind::Cpu);
        assert_eq!(resolved.selection.active, BackendKind::Cpu);
        assert!(!resolved.selection.used_fallback());
        assert!(resolved.selection.fallback_reason.is_none());
        assert_eq!(resolved.backend.info().kind, BackendKind::Cpu);
    }

    #[test]
    fn selection_falls_back_to_cpu_for_unavailable_kinds() {
        for kind in [
            BackendKind::Cuda,
            BackendKind::Hip,
            BackendKind::Sycl,
            BackendKind::Metal,
        ] {
            let resolved = select_backend(kind);
            assert_eq!(resolved.selection.requested, kind);
            assert_eq!(resolved.selection.active, BackendKind::Cpu);
            assert!(resolved.selection.used_fallback());
            let reason = resolved.selection.fallback_reason.expect("fallback reason");
            assert!(reason.contains(kind.as_str()), "reason: {reason}");
            assert!(reason.contains("unavailable"), "reason: {reason}");
            assert_eq!(resolved.backend.info().kind, BackendKind::Cpu);
            // The fallback backend is a working CPU reference, not a stub.
            let product = resolved
                .backend
                .gemv(
                    &Tensor::from_f32([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
                    &[1.0, 1.0],
                )
                .unwrap();
            assert_eq!(product, vec![3.0, 7.0]);
        }
    }

    #[test]
    fn backend_errors_display_and_source() {
        use std::error::Error;
        let error = match open_backend(BackendKind::Metal) {
            Err(error) => error,
            Ok(_) => panic!("metal opened without an implementation"),
        };
        assert_eq!(error.unavailable_kind(), Some(BackendKind::Metal));
        assert!(error.to_string().contains("metal unavailable for open"));
        assert!(error.source().is_none());

        let shape_error = cpu()
            .matmul(
                &Tensor::from_f32([2, 3], vec![0.0; 6]).unwrap(),
                &Tensor::from_f32([2, 2], vec![0.0; 4]).unwrap(),
            )
            .unwrap_err();
        assert_eq!(shape_error.unavailable_kind(), None);
        assert!(shape_error.source().is_some());
        assert!(shape_error.to_string().contains("matmul"));
    }
}
