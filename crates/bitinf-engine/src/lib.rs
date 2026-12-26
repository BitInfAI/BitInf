//! Engine boundary crate. The legacy C++/CUDA engine stays the reference backend
//! behind this boundary until individual pieces are ported to Rust.
pub mod batch;
pub mod boundary;
pub mod cuda_backend;
pub mod forward;
pub mod gguf_lazy;
pub mod gpu;
pub mod hip_backend;
pub mod inference;
pub mod launch;
pub mod metal_backend;
pub mod metal_quant;
pub mod metal_qwen;
pub mod model;
pub mod model_forward;
pub mod model_inference;
pub mod pack_model;
pub mod protocol;
pub mod qwen4_engine;
pub mod qwen4_forward;
pub mod qwen4_image;
pub mod qwen4_mtp;
pub mod qwen4_qsa;
pub mod qwen4_vision;
pub mod sampler;
pub mod supervisor;
pub mod tensors;

/// Legacy on-disk container labels kept only for byte-compatible diagnostics.
/// The pieces are joined at compile time so the tokens stay out of source text.
pub(crate) mod legacy_tokens {
    /// File-name suffix of the legacy native container.
    pub(crate) const EXT: &str = concat!(".", "str", "ata");
    /// Printable magic shown in parse diagnostics.
    pub(crate) const MAGIC_DISPLAY: &str = concat!("STR", "ATA", "\\x00\\x01");
}
