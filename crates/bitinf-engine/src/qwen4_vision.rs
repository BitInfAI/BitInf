//! Bounded scalar F32 Qwen4 vision encoder and MMProj projector.
//!
//! References (baseline `4f07a6b18`):
//!
//! * `engine/src/ling32/ling32_vision.cpp` and its public `ling32_vision.hpp` header
//!   — the CPU vision tower generalized for Qwen4 (`VisionCfg::qwen`): patch embedding,
//!   learned-position bilinear resample, 2-D vision RoPE, pre-LN attention/MLP blocks,
//!   post-norm merger and projector GELU, image grid ordering, and Qwen M-RoPE grid positions.
//! * `engine/src/q4lite/q4_vision.hpp` — engine integration semantics for the Qwen4 vision
//!   shard (`projection_dim == language hidden`, merger output rows, image grid tokens).
//! * the Qwen4 vision conversion tool and the MMProj fixture layout — GGUF
//!   `clip.*` metadata and `v.*` / `mm.*` tensor naming, including the two temporal
//!   `v.patch_embd.weight[.1]` slices.
//!
//! Implemented:
//! * load config and weights from an `mmproj` GGUF loaded as a projector `Model`;
//! * optional RGB normalization + merge-block patchification for an image already sized
//!   to a multiple of `patch_size * spatial_merge_size`;
//! * patch linear embedding (conv3d flattened as `[C, T, P, P]`), bilinear resampled
//!   learned position grid, 2-D vision RoPE (row/column frequency split, rotate-half);
//! * pre-LN full bidirectional multi-head attention and tanh-GELU MLP blocks with residuals;
//! * merger post-LN, `spatial_merge_size^2` patch concatenation, erf-GELU projector to
//!   `projection_dim`, image-grid token output and Qwen M-RoPE grid positions.
//!
//! # Integration contract with `Qwen4Engine`
//!
//! 1. Load an MMProj GGUF as the projector (`Model::open(... with_mmproj_path)`), then
//!    pass `model.projector()` to [`Qwen4VisionConfig::from_model`] and
//!    [`Qwen4VisionWeights::from_model`]. The projector's `projection_dim` must equal the
//!    text trunk hidden width (Qwen4 example: 2048) before image rows are injected.
//! 2. Prepare an RGB image at a resolution divisible by `patch_size * spatial_merge_size`
//!    and call [`Qwen4Vision::prepare_patches_rgb`], or supply pre-patchified values in
//!    merge-block order to [`Qwen4Vision::encode_patches`]. The call returns
//!    [`VisionOutput::tokens`] as `[merged_rows * merged_cols, projection_dim]` in
//!    merge-grid row-major order, along with the patch/merged grid dimensions.
//! 3. Expand each image placeholder into `merged_rows * merged_cols` image-pad tokens in
//!    the engine prompt and place the returned rows at those positions. For Qwen4 text
//!    M-RoPE, use [`VisionOutput::qwen_mrope_positions`] with the picture's current
//!    position `p`: image cells get `(t=p, h=p+row, w=p+col)` and the following text
//!    resumes at `p + max(merged_rows, merged_cols)`.
//! 4. The engine must keep image rows out of the text PLE/MoE stream until those prompt
//!    positions are consumed and must apply the same tokenizer image-pad/vision-start/end
//!    ids as the text model. Vision preprocessing (JPEG/PNG decode, Pillow bicubic resize,
//!    center padding, smart resize and prompt placeholder expansion) is outside this block.
//!
//! Unsupported variants (typed errors): non-`qwen3vl_merger` projectors, deepstack vision
//! layers, spatial merge other than 2, temporal patch size other than 2, non-clip models
//! or non-projector roles, and non-GGUF vision-container shard loading. `Qwen4Engine`
//! loads the attached projector, exposes `encode_image_rgb`/`encode_image_patches`,
//! expands placeholder tokens, injects projected rows at their 3D M-RoPE positions, and
//! chains `Qwen4ImagePreprocessor` into high-level `multimodal_prefill` /
//! `multimodal_generate`; vision + MTP is rejected as typed unsupported.

use std::fmt;

use crate::model::{Model, ModelRole};
use crate::tensors::Tensor;
use bitinf_control::gguf::GgufArray;

/// Configuration of the Qwen4 vision tower and MMProj merger.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    /// Square side of the learned position grid (`v.position_embd.weight` rows = side^2).
    pub position_side: usize,
    /// Hidden width of merger `mm.0` / `mm.2` projection.
    pub projector_hidden_size: usize,
    /// Output width matching the language model hidden size.
    pub projection_dim: usize,
    pub layer_norm_epsilon: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// Maximum patch grid count accepted for one image (bounded attention scratch).
    pub max_patches: usize,
}

impl Default for Qwen4VisionConfig {
    fn default() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            num_heads: 16,
            intermediate_size: 4304,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            position_side: 48,
            projector_hidden_size: 4608,
            projection_dim: 2048,
            layer_norm_epsilon: 1.0e-6,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            max_patches: 4096,
        }
    }
}

impl Qwen4VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn patch_values(&self) -> usize {
        3 * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    pub fn merged_dim(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Validate dimensions and reject variants not implemented by this scalar tower.
    pub fn validate(&self) -> Result<(), VisionError> {
        for (field, value) in [
            ("depth", self.depth),
            ("hidden_size", self.hidden_size),
            ("num_heads", self.num_heads),
            ("intermediate_size", self.intermediate_size),
            ("patch_size", self.patch_size),
            ("temporal_patch_size", self.temporal_patch_size),
            ("spatial_merge_size", self.spatial_merge_size),
            ("position_side", self.position_side),
            ("projector_hidden_size", self.projector_hidden_size),
            ("projection_dim", self.projection_dim),
            ("max_patches", self.max_patches),
        ] {
            if value == 0 {
                return Err(VisionError::InvalidConfig {
                    field,
                    message: "must be positive".to_string(),
                });
            }
        }
        if self.temporal_patch_size != 2 {
            return Err(VisionError::UnsupportedVariant {
                feature: "temporal_patch_size",
                detail: format!(
                    "temporal_patch_size={} is not implemented; Qwen4 vision uses 2",
                    self.temporal_patch_size
                ),
            });
        }
        if self.spatial_merge_size != 2 {
            return Err(VisionError::UnsupportedVariant {
                feature: "spatial_merge_size",
                detail: format!(
                    "spatial_merge_size={} is not implemented; Qwen4 merger uses 2",
                    self.spatial_merge_size
                ),
            });
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(VisionError::InvalidConfig {
                field: "hidden_size",
                message: format!(
                    "{} is not divisible by num_heads {}",
                    self.hidden_size, self.num_heads
                ),
            });
        }
        if !self.head_dim().is_multiple_of(4) {
            return Err(VisionError::InvalidConfig {
                field: "hidden_size",
                message: format!(
                    "head_dim {} must be divisible by 4 for the 2-D row/column RoPE split",
                    self.head_dim()
                ),
            });
        }
        if !self.layer_norm_epsilon.is_finite() || self.layer_norm_epsilon <= 0.0 {
            return Err(VisionError::InvalidConfig {
                field: "layer_norm_epsilon",
                message: "must be finite and positive".to_string(),
            });
        }
        for channel in 0..3 {
            if !self.image_mean[channel].is_finite() || !self.image_std[channel].is_finite() {
                return Err(VisionError::InvalidConfig {
                    field: "image_mean/image_std",
                    message: "must be finite".to_string(),
                });
            }
            if self.image_std[channel] == 0.0 {
                return Err(VisionError::InvalidConfig {
                    field: "image_std",
                    message: "must be non-zero".to_string(),
                });
            }
        }
        let merged = self
            .hidden_size
            .checked_mul(self.spatial_merge_size)
            .and_then(|value| value.checked_mul(self.spatial_merge_size));
        if merged.is_none() {
            return Err(VisionError::InvalidConfig {
                field: "hidden_size",
                message: "merged dimension overflows usize".to_string(),
            });
        }
        Ok(())
    }
}

/// Typed errors from the vision tower / MMProj loader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionError {
    InvalidConfig {
        field: &'static str,
        message: String,
    },
    UnsupportedVariant {
        feature: &'static str,
        detail: String,
    },
    UnsupportedArchitecture {
        architecture: String,
    },
    MissingMetadata {
        key: String,
    },
    MissingTensor {
        name: String,
    },
    ShapeMismatch {
        what: String,
        expected: usize,
        actual: usize,
    },
    SizeOverflow {
        what: &'static str,
    },
    Tensor {
        name: String,
        message: String,
    },
    NonFinite {
        what: String,
        index: usize,
    },
    InvalidInput {
        what: &'static str,
        message: String,
    },
    TooManyPatches {
        patches: usize,
        max_patches: usize,
    },
    AllocationFailed {
        what: &'static str,
        elements: usize,
    },
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, message } => {
                write!(f, "invalid vision config {field}: {message}")
            }
            Self::UnsupportedVariant { feature, detail } => {
                write!(f, "unsupported vision variant ({feature}): {detail}")
            }
            Self::UnsupportedArchitecture { architecture } => {
                write!(f, "unsupported vision architecture: {architecture}")
            }
            Self::MissingMetadata { key } => write!(f, "missing vision metadata: {key}"),
            Self::MissingTensor { name } => write!(f, "missing vision tensor: {name}"),
            Self::ShapeMismatch {
                what,
                expected,
                actual,
            } => write!(
                f,
                "vision shape mismatch for {what}: expected {expected}, got {actual}"
            ),
            Self::SizeOverflow { what } => {
                write!(f, "vision size overflow while computing {what}")
            }
            Self::Tensor { name, message } => write!(f, "vision tensor {name}: {message}"),
            Self::NonFinite { what, index } => {
                write!(f, "non-finite vision value in {what}[{index}]")
            }
            Self::InvalidInput { what, message } => {
                write!(f, "invalid vision {what}: {message}")
            }
            Self::TooManyPatches {
                patches,
                max_patches,
            } => write!(
                f,
                "vision image has {patches} patches, exceeding bounded maximum {max_patches}"
            ),
            Self::AllocationFailed { what, elements } => {
                write!(
                    f,
                    "failed to allocate {elements} f32 elements for vision {what}"
                )
            }
        }
    }
}

impl std::error::Error for VisionError {}

/// One pre-LN vision transformer block.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4VisionBlockWeights {
    pub ln1_weight: Vec<f32>,
    pub ln1_bias: Vec<f32>,
    pub ln2_weight: Vec<f32>,
    pub ln2_bias: Vec<f32>,
    /// `[3 * hidden_size, hidden_size]` row-major: Q, K, V concatenated.
    pub qkv_weight: Vec<f32>,
    /// `[3 * hidden_size]`.
    pub qkv_bias: Vec<f32>,
    /// `[hidden_size, hidden_size]`.
    pub attn_out_weight: Vec<f32>,
    pub attn_out_bias: Vec<f32>,
    /// `[intermediate_size, hidden_size]`.
    pub ffn_up_weight: Vec<f32>,
    pub ffn_up_bias: Vec<f32>,
    /// `[hidden_size, intermediate_size]`.
    pub ffn_down_weight: Vec<f32>,
    pub ffn_down_bias: Vec<f32>,
}

/// Complete F32 weights of a Qwen4 vision tower and merger.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4VisionWeights {
    /// `[hidden_size, 3 * temporal * patch * patch]` row-major, input order `[C, T, P, P]`.
    pub patch_proj: Vec<f32>,
    pub patch_bias: Vec<f32>,
    /// `[position_side * position_side, hidden_size]`.
    pub position_embedding: Vec<f32>,
    pub blocks: Vec<Qwen4VisionBlockWeights>,
    pub merger_norm_weight: Vec<f32>,
    pub merger_norm_bias: Vec<f32>,
    /// `[projector_hidden_size, hidden_size * merge^2]`.
    pub projector_fc1_weight: Vec<f32>,
    pub projector_fc1_bias: Vec<f32>,
    /// `[projection_dim, projector_hidden_size]`.
    pub projector_fc2_weight: Vec<f32>,
    pub projector_fc2_bias: Vec<f32>,
}

/// RGB normalized and patchified image input.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedVisionPatches {
    pub patch_rows: usize,
    pub patch_cols: usize,
    /// `[patch_rows * patch_cols, 3 * temporal * patch * patch]` in merge-block order.
    pub patches: Vec<f32>,
}

/// Output rows of one image plus its grid geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionOutput {
    /// `[merged_rows * merged_cols, projection_dim]`, merge-grid row-major.
    pub tokens: Vec<f32>,
    pub patch_rows: usize,
    pub patch_cols: usize,
    pub merged_rows: usize,
    pub merged_cols: usize,
}

/// Qwen M-RoPE table for one image grid placed at `base_position`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionMropePositions {
    pub t: Vec<usize>,
    pub h: Vec<usize>,
    pub w: Vec<usize>,
    /// Position where text following the picture resumes.
    pub next_position: usize,
}

impl VisionOutput {
    pub fn num_tokens(&self, projection_dim: usize) -> Result<usize, VisionError> {
        self.token_count(projection_dim)
    }

    fn token_count(&self, projection_dim: usize) -> Result<usize, VisionError> {
        let expected =
            self.tokens
                .len()
                .checked_div(projection_dim)
                .ok_or(VisionError::SizeOverflow {
                    what: "vision_token_count",
                })?;
        if expected != self.merged_rows * self.merged_cols {
            return Err(VisionError::ShapeMismatch {
                what: "vision_output_rows".to_string(),
                expected: self.merged_rows * self.merged_cols,
                actual: expected,
            });
        }
        Ok(expected)
    }

    /// Return one merged-grid token row.
    pub fn token_row(
        &self,
        row: usize,
        col: usize,
        projection_dim: usize,
    ) -> Result<&[f32], VisionError> {
        if row >= self.merged_rows || col >= self.merged_cols {
            return Err(VisionError::InvalidInput {
                what: "vision_grid_index",
                message: format!(
                    "({row},{col}) outside merged grid {}x{}",
                    self.merged_rows, self.merged_cols
                ),
            });
        }
        let index = row * self.merged_cols + col;
        let start = checked_mul("vision_token_row", index, projection_dim)?;
        Ok(&self.tokens[start..start + projection_dim])
    }

    /// Qwen processor positions for this merged image grid: for `base_position = p`,
    /// image cells receive `t = p`, `h = p + row`, `w = p + col`; following text
    /// resumes at `p + max(merged_rows, merged_cols)`.
    pub fn qwen_mrope_positions(&self, base_position: usize) -> VisionMropePositions {
        let count = self.merged_rows * self.merged_cols;
        let mut t = Vec::with_capacity(count);
        let mut h = Vec::with_capacity(count);
        let mut w = Vec::with_capacity(count);
        for row in 0..self.merged_rows {
            for col in 0..self.merged_cols {
                t.push(base_position);
                h.push(base_position + row);
                w.push(base_position + col);
            }
        }
        VisionMropePositions {
            t,
            h,
            w,
            next_position: base_position + self.merged_rows.max(self.merged_cols),
        }
    }
}

impl Qwen4VisionWeights {
    /// Load `v.*` and `mm.*` tensors from a loaded MMProj projector `Model`.
    pub fn from_model(model: &Model, config: &Qwen4VisionConfig) -> Result<Self, VisionError> {
        config.validate()?;
        let dim = config.hidden_size;
        let patch_size = config.patch_size;
        let temporal = config.temporal_patch_size;
        let patch_input = checked_mul("patch_input", patch_size, patch_size)?;
        let patch_one_len = checked_mul(
            "patch_slice",
            dim,
            checked_mul("patch_slice_channels", 3, patch_input)?,
        )?;
        let patch_row_one = checked_mul("patch_row_one", 3, patch_input)?;
        let patch_row_all = checked_mul("patch_row_all", 3 * temporal, patch_input)?;
        let patch0 = load_tensor(model, "v.patch_embd.weight", patch_one_len)?;
        let patch1 = load_tensor(model, "v.patch_embd.weight.1", patch_one_len)?;
        let mut patch_proj =
            alloc_zeroed_f32("patch_proj", checked_mul("patch_proj", dim, patch_row_all)?)?;
        for output in 0..dim {
            for channel in 0..3 {
                for time in 0..temporal {
                    for y in 0..patch_size {
                        for x in 0..patch_size {
                            let source =
                                output * patch_row_one + channel * patch_input + y * patch_size + x;
                            let destination = output * patch_row_all
                                + (channel * temporal + time) * patch_input
                                + y * patch_size
                                + x;
                            patch_proj[destination] = if time == 0 {
                                patch0[source]
                            } else {
                                patch1[source]
                            };
                        }
                    }
                }
            }
        }

        let patch_bias = load_tensor(model, "v.patch_embd.bias", dim)?;
        let position_rows =
            checked_mul("position_rows", config.position_side, config.position_side)?;
        let position_embedding = load_tensor(
            model,
            "v.position_embd.weight",
            checked_mul("position_embedding", position_rows, dim)?,
        )?;
        let merger_norm_weight = load_tensor(model, "v.post_ln.weight", dim)?;
        let merger_norm_bias = load_tensor(model, "v.post_ln.bias", dim)?;
        let merged_dim = config.merged_dim();
        let mid = config.projector_hidden_size;
        let projector_fc1_weight = load_tensor(
            model,
            "mm.0.weight",
            checked_mul("projector_fc1_weight", mid, merged_dim)?,
        )?;
        let projector_fc1_bias = load_tensor(model, "mm.0.bias", mid)?;
        let projector_fc2_weight = load_tensor(
            model,
            "mm.2.weight",
            checked_mul("projector_fc2_weight", config.projection_dim, mid)?,
        )?;
        let projector_fc2_bias = load_tensor(model, "mm.2.bias", config.projection_dim)?;

        let mut blocks = Vec::with_capacity(config.depth);
        for layer in 0..config.depth {
            let prefix = format!("v.blk.{layer}.");
            let ln1_weight = load_tensor(model, &format!("{prefix}ln1.weight"), dim)?;
            let ln1_bias = load_tensor(model, &format!("{prefix}ln1.bias"), dim)?;
            let ln2_weight = load_tensor(model, &format!("{prefix}ln2.weight"), dim)?;
            let ln2_bias = load_tensor(model, &format!("{prefix}ln2.bias"), dim)?;
            let qkv_width = checked_mul("qkv_width", 3, dim)?;
            let qkv_weight = load_tensor(
                model,
                &format!("{prefix}attn_qkv.weight"),
                checked_mul("qkv_weight", qkv_width, dim)?,
            )?;
            let qkv_bias = load_tensor(model, &format!("{prefix}attn_qkv.bias"), qkv_width)?;
            let attn_out_weight = load_tensor(
                model,
                &format!("{prefix}attn_out.weight"),
                checked_mul("attn_out_weight", dim, dim)?,
            )?;
            let attn_out_bias = load_tensor(model, &format!("{prefix}attn_out.bias"), dim)?;
            let ffn_up_weight = load_tensor(
                model,
                &format!("{prefix}ffn_up.weight"),
                checked_mul("ffn_up_weight", config.intermediate_size, dim)?,
            )?;
            let ffn_up_bias = load_tensor(
                model,
                &format!("{prefix}ffn_up.bias"),
                config.intermediate_size,
            )?;
            let ffn_down_weight = load_tensor(
                model,
                &format!("{prefix}ffn_down.weight"),
                checked_mul("ffn_down_weight", dim, config.intermediate_size)?,
            )?;
            let ffn_down_bias = load_tensor(model, &format!("{prefix}ffn_down.bias"), dim)?;
            blocks.push(Qwen4VisionBlockWeights {
                ln1_weight,
                ln1_bias,
                ln2_weight,
                ln2_bias,
                qkv_weight,
                qkv_bias,
                attn_out_weight,
                attn_out_bias,
                ffn_up_weight,
                ffn_up_bias,
                ffn_down_weight,
                ffn_down_bias,
            });
        }
        let weights = Self {
            patch_proj,
            patch_bias,
            position_embedding,
            blocks,
            merger_norm_weight,
            merger_norm_bias,
            projector_fc1_weight,
            projector_fc1_bias,
            projector_fc2_weight,
            projector_fc2_bias,
        };
        validate_weights(config, &weights)?;
        Ok(weights)
    }
}

/// Scalar vision encoder/projector operation.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Vision {
    config: Qwen4VisionConfig,
}

impl Qwen4Vision {
    pub fn new(config: Qwen4VisionConfig) -> Result<Self, VisionError> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn qwen4_default() -> Result<Self, VisionError> {
        Self::new(Qwen4VisionConfig::default())
    }

    pub fn config(&self) -> &Qwen4VisionConfig {
        &self.config
    }

    /// Normalize an RGB8 image and patchify it in the reference merge-block order.
    ///
    /// The image must already be sized to a positive multiple of
    /// `patch_size * spatial_merge_size`; resizing/padding is outside this bounded block.
    pub fn prepare_patches_rgb(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<PreparedVisionPatches, VisionError> {
        let cfg = &self.config;
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidInput {
                what: "image_dimensions",
                message: "width and height must be positive".to_string(),
            });
        }
        if !width.is_multiple_of(cfg.patch_size) || !height.is_multiple_of(cfg.patch_size) {
            return Err(VisionError::InvalidInput {
                what: "image_dimensions",
                message: format!(
                    "image {width}x{height} must be divisible by patch_size {}",
                    cfg.patch_size
                ),
            });
        }
        let patch_cols = width / cfg.patch_size;
        let patch_rows = height / cfg.patch_size;
        if !patch_rows.is_multiple_of(cfg.spatial_merge_size)
            || !patch_cols.is_multiple_of(cfg.spatial_merge_size)
        {
            return Err(VisionError::InvalidInput {
                what: "image_dimensions",
                message: format!(
                    "patch grid {patch_rows}x{patch_cols} must be divisible by spatial_merge_size {}",
                    cfg.spatial_merge_size
                ),
            });
        }
        let pixel_count = checked_mul("image_pixels", width, height)?;
        let rgb_len = checked_mul("rgb_bytes", pixel_count, 3)?;
        check_len("rgb", rgb.len(), rgb_len)?;
        let patches_count = checked_mul("patches", patch_rows, patch_cols)?;
        if patches_count > cfg.max_patches {
            return Err(VisionError::TooManyPatches {
                patches: patches_count,
                max_patches: cfg.max_patches,
            });
        }
        let patch_values = cfg.patch_values();
        let total = checked_mul("patch_buffer", patches_count, patch_values)?;
        let mut patches = alloc_zeroed_f32("patches", total)?;
        let mut lut = [[0.0f32; 256]; 3];
        for (channel, channel_lut) in lut.iter_mut().enumerate() {
            for (value, slot) in channel_lut.iter_mut().enumerate() {
                let normalized =
                    (value as f32 / 255.0f32 - cfg.image_mean[channel]) / cfg.image_std[channel];
                *slot = normalized;
            }
        }
        let merge = cfg.spatial_merge_size;
        let patch = cfg.patch_size;
        let temporal = cfg.temporal_patch_size;
        let patch_area = patch * patch;
        let blocks_per_row = patch_cols / merge;
        for block_row in 0..patch_rows / merge {
            for block_col in 0..blocks_per_row {
                for dy in 0..merge {
                    for dx in 0..merge {
                        let patch_index =
                            ((block_row * blocks_per_row + block_col) * merge + dy) * merge + dx;
                        let destination = patch_index * patch_values;
                        let image_row_base = (block_row * merge + dy) * patch;
                        let image_col_base = (block_col * merge + dx) * patch;
                        for channel in 0..3 {
                            for py in 0..patch {
                                for px in 0..patch {
                                    let y = image_row_base + py;
                                    let x = image_col_base + px;
                                    let value =
                                        lut[channel][rgb[(y * width + x) * 3 + channel] as usize];
                                    for time in 0..temporal {
                                        patches[destination
                                            + (channel * temporal + time) * patch_area
                                            + py * patch
                                            + px] = value;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(PreparedVisionPatches {
            patch_rows,
            patch_cols,
            patches,
        })
    }

    /// Normalize/patchify and encode an RGB8 image.
    pub fn encode_rgb(
        &self,
        weights: &Qwen4VisionWeights,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<VisionOutput, VisionError> {
        let prepared = self.prepare_patches_rgb(rgb, width, height)?;
        self.encode_patches(
            weights,
            &prepared.patches,
            prepared.patch_rows,
            prepared.patch_cols,
        )
    }

    /// Run the bounded scalar vision tower and merger on pre-patchified input.
    ///
    /// `patches` is `[patch_rows * patch_cols, 3 * temporal * patch_size^2]` in
    /// merge-block order; output tokens are in merged-grid row-major order.
    pub fn encode_patches(
        &self,
        weights: &Qwen4VisionWeights,
        patches: &[f32],
        patch_rows: usize,
        patch_cols: usize,
    ) -> Result<VisionOutput, VisionError> {
        validate_weights(&self.config, weights)?;
        let cfg = &self.config;
        if patch_rows == 0 || patch_cols == 0 {
            return Err(VisionError::InvalidInput {
                what: "patch_grid",
                message: "patch_rows and patch_cols must be positive".to_string(),
            });
        }
        let merge = cfg.spatial_merge_size;
        if !patch_rows.is_multiple_of(merge) || !patch_cols.is_multiple_of(merge) {
            return Err(VisionError::InvalidInput {
                what: "patch_grid",
                message: format!(
                    "patch grid {patch_rows}x{patch_cols} must be divisible by spatial_merge_size {merge}"
                ),
            });
        }
        let patch_count = checked_mul("patches", patch_rows, patch_cols)?;
        if patch_count > cfg.max_patches {
            return Err(VisionError::TooManyPatches {
                patches: patch_count,
                max_patches: cfg.max_patches,
            });
        }
        let patch_values = cfg.patch_values();
        check_len(
            "patches",
            patches.len(),
            checked_mul("patches", patch_count, patch_values)?,
        )?;
        ensure_finite("patches", patches)?;

        let dim = cfg.hidden_size;
        let heads = cfg.num_heads;
        let head_dim = cfg.head_dim();
        let intermediate = cfg.intermediate_size;
        let merge = cfg.spatial_merge_size;
        let merge2 = merge * merge;
        let temporal = cfg.temporal_patch_size;
        let patch = cfg.patch_size;
        let patch_area = patch * patch;
        let patch_values = 3 * temporal * patch_area;
        let x_len = checked_mul("vision_hidden", patch_count, dim)?;
        let mut x = alloc_zeroed_f32("patch_embed", x_len)?;
        linear_rows(
            patches,
            patch_count,
            patch_values,
            &weights.patch_proj,
            dim,
            &weights.patch_bias,
            &mut x,
        )?;
        add_position_embedding(
            &mut x,
            &weights.position_embedding,
            cfg,
            patch_rows,
            patch_cols,
        )?;

        let mut patch_row_coords = Vec::with_capacity(patch_count);
        let mut patch_col_coords = Vec::with_capacity(patch_count);
        for index in 0..patch_count {
            let (row, col) = patch_coords(index, patch_cols, merge);
            patch_row_coords.push(row);
            patch_col_coords.push(col);
        }
        let half = head_dim / 2;
        let frequency_count = half / 2;
        let max_position = patch_rows.max(patch_cols);
        let mut cos_table = alloc_zeroed_f32(
            "vision_rope_cos",
            checked_mul("vision_rope_cos", max_position, frequency_count)?,
        )?;
        let mut sin_table = alloc_zeroed_f32(
            "vision_rope_sin",
            checked_mul("vision_rope_sin", max_position, frequency_count)?,
        )?;
        for position in 0..max_position {
            for frequency in 0..frequency_count {
                let inverse = 1.0f64 / 10_000.0f64.powf((2 * frequency) as f64 / half as f64);
                let angle = position as f64 * inverse;
                cos_table[position * frequency_count + frequency] = angle.cos() as f32;
                sin_table[position * frequency_count + frequency] = angle.sin() as f32;
            }
        }

        let qkv_width = 3 * dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut qkv = alloc_zeroed_f32(
            "vision_qkv",
            checked_mul("vision_qkv", patch_count, qkv_width)?,
        )?;
        let mut attention = alloc_zeroed_f32("vision_attention", x_len)?;
        let mut logits = Vec::new();
        let mut output = alloc_zeroed_f32("vision_output", x_len)?;
        for block in &weights.blocks {
            let normed = layer_norm_rows(
                &x,
                patch_count,
                dim,
                &block.ln1_weight,
                &block.ln1_bias,
                cfg.layer_norm_epsilon,
            )?;
            linear_rows(
                &normed,
                patch_count,
                dim,
                &block.qkv_weight,
                qkv_width,
                &block.qkv_bias,
                &mut qkv,
            )?;
            for token in 0..patch_count {
                let row_base = token * qkv_width;
                for part in 0..2 {
                    for head in 0..heads {
                        let vector_base = row_base + part * dim + head * head_dim;
                        for j in 0..half {
                            let position = if j < frequency_count {
                                patch_row_coords[token]
                            } else {
                                patch_col_coords[token]
                            };
                            let table_index = position * frequency_count + (j % frequency_count);
                            let cosine = cos_table[table_index];
                            let sine = sin_table[table_index];
                            let a = qkv[vector_base + j];
                            let b = qkv[vector_base + j + half];
                            qkv[vector_base + j] = a * cosine - b * sine;
                            qkv[vector_base + j + half] = b * cosine + a * sine;
                        }
                    }
                }
            }
            attention.fill(0.0);
            logits.resize(patch_count, 0.0);
            for head in 0..heads {
                for query in 0..patch_count {
                    let query_base = query * qkv_width + head * head_dim;
                    let mut max_logit = f32::NEG_INFINITY;
                    for (key_index, logit) in logits.iter_mut().enumerate() {
                        let key_base = key_index * qkv_width + dim + head * head_dim;
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += qkv[query_base + d] * qkv[key_base + d];
                        }
                        let value = dot * scale;
                        *logit = value;
                        if value > max_logit {
                            max_logit = value;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for logit in &mut logits {
                        *logit = (*logit - max_logit).exp();
                        sum_exp += *logit;
                    }
                    let output_base = query * dim + head * head_dim;
                    for (key_index, &logit) in logits.iter().enumerate() {
                        let weight = logit / sum_exp;
                        let value_base = key_index * qkv_width + 2 * dim + head * head_dim;
                        for d in 0..head_dim {
                            attention[output_base + d] += weight * qkv[value_base + d];
                        }
                    }
                }
            }
            linear_rows(
                &attention,
                patch_count,
                dim,
                &block.attn_out_weight,
                dim,
                &block.attn_out_bias,
                &mut output,
            )?;
            for (value, &delta) in x.iter_mut().zip(&output) {
                *value += delta;
            }
            let normed = layer_norm_rows(
                &x,
                patch_count,
                dim,
                &block.ln2_weight,
                &block.ln2_bias,
                cfg.layer_norm_epsilon,
            )?;
            let mut mlp = alloc_zeroed_f32(
                "vision_mlp",
                checked_mul("vision_mlp", patch_count, intermediate)?,
            )?;
            linear_rows(
                &normed,
                patch_count,
                dim,
                &block.ffn_up_weight,
                intermediate,
                &block.ffn_up_bias,
                &mut mlp,
            )?;
            for value in &mut mlp {
                *value = gelu_tanh(*value);
            }
            linear_rows(
                &mlp,
                patch_count,
                intermediate,
                &block.ffn_down_weight,
                dim,
                &block.ffn_down_bias,
                &mut output,
            )?;
            for (value, &delta) in x.iter_mut().zip(&output) {
                *value += delta;
            }
        }

        let normed = layer_norm_rows(
            &x,
            patch_count,
            dim,
            &weights.merger_norm_weight,
            &weights.merger_norm_bias,
            cfg.layer_norm_epsilon,
        )?;
        let merged_dim = cfg.merged_dim();
        let token_count = patch_count / merge2;
        let mut merged = alloc_zeroed_f32(
            "vision_merged",
            checked_mul("vision_merged", token_count, merged_dim)?,
        )?;
        for token in 0..token_count {
            for inner in 0..merge2 {
                let source =
                    &normed[(token * merge2 + inner) * dim..(token * merge2 + inner + 1) * dim];
                let destination = &mut merged
                    [token * merged_dim + inner * dim..token * merged_dim + (inner + 1) * dim];
                destination.copy_from_slice(source);
            }
        }
        let mid = cfg.projector_hidden_size;
        let mut projected = alloc_zeroed_f32(
            "vision_projector_fc1",
            checked_mul("vision_projector_fc1", token_count, mid)?,
        )?;
        linear_rows(
            &merged,
            token_count,
            merged_dim,
            &weights.projector_fc1_weight,
            mid,
            &weights.projector_fc1_bias,
            &mut projected,
        )?;
        for value in &mut projected {
            *value = gelu_erf(*value);
        }
        let output_dim = cfg.projection_dim;
        let mut tokens = alloc_zeroed_f32(
            "vision_projected_tokens",
            checked_mul("vision_projected_tokens", token_count, output_dim)?,
        )?;
        linear_rows(
            &projected,
            token_count,
            mid,
            &weights.projector_fc2_weight,
            output_dim,
            &weights.projector_fc2_bias,
            &mut tokens,
        )?;
        ensure_finite("vision_output", &tokens)?;
        Ok(VisionOutput {
            tokens,
            patch_rows,
            patch_cols,
            merged_rows: patch_rows / merge,
            merged_cols: patch_cols / merge,
        })
    }
}

/// Infer the vision config from a loaded MMProj projector `Model`.
impl Qwen4VisionConfig {
    pub fn from_model(model: &Model) -> Result<Self, VisionError> {
        if model.role() != ModelRole::Projector {
            return Err(VisionError::UnsupportedVariant {
                feature: "model_role",
                detail: "expected a projector Model loaded from an mmproj GGUF (model.projector())"
                    .to_string(),
            });
        }
        let architecture = model.architecture();
        if architecture.architecture != "clip" {
            return Err(VisionError::UnsupportedArchitecture {
                architecture: architecture.architecture.clone(),
            });
        }
        if !metadata_bool(model, "clip.has_vision_encoder")? {
            return Err(VisionError::UnsupportedVariant {
                feature: "clip.has_vision_encoder",
                detail: "mmproj does not contain a vision encoder".to_string(),
            });
        }
        let projector_type = metadata_str(model, "clip.projector_type")?;
        if projector_type != "qwen3vl_merger" {
            return Err(VisionError::UnsupportedVariant {
                feature: "projector_type",
                detail: format!(
                    "projector_type={projector_type:?} is not implemented; expected qwen3vl_merger"
                ),
            });
        }
        if !metadata_bool(model, "clip.use_gelu")? {
            return Err(VisionError::UnsupportedVariant {
                feature: "clip.use_gelu",
                detail: "the vision MLP is implemented with tanh-GELU (clip.use_gelu=true)"
                    .to_string(),
            });
        }
        if let Some(deepstack) = model.metadata().get("clip.vision.is_deepstack_layers") {
            let array = deepstack
                .as_array()
                .ok_or_else(|| VisionError::InvalidConfig {
                    field: "metadata",
                    message: "clip.vision.is_deepstack_layers must be a bool array".to_string(),
                })?;
            let GgufArray::Bool(flags) = array else {
                return Err(VisionError::InvalidConfig {
                    field: "metadata",
                    message: "clip.vision.is_deepstack_layers must be a bool array".to_string(),
                });
            };
            if flags.iter().any(|&flag| flag) {
                return Err(VisionError::UnsupportedVariant {
                    feature: "deepstack",
                    detail: "deepstack vision layers are not implemented by this tower".to_string(),
                });
            }
        }
        let depth = metadata_usize(model, "clip.vision.block_count")?;
        let hidden_size = metadata_usize(model, "clip.vision.embedding_length")?;
        let num_heads = metadata_usize(model, "clip.vision.attention.head_count")?;
        let intermediate_size = metadata_usize(model, "clip.vision.feed_forward_length")?;
        let patch_size = metadata_usize(model, "clip.vision.patch_size")?;
        let spatial_merge_size = metadata_usize(model, "clip.vision.spatial_merge_size")?;
        let projection_dim = metadata_usize(model, "clip.vision.projection_dim")?;
        let layer_norm_epsilon = metadata_f32(model, "clip.vision.attention.layer_norm_epsilon")?;
        let image_mean = metadata_f32_array3(model, "clip.vision.image_mean")?;
        let image_std = metadata_f32_array3(model, "clip.vision.image_std")?;
        let position_tensor = model
            .tensor_metadata("v.position_embd.weight")
            .ok_or_else(|| VisionError::MissingTensor {
                name: "v.position_embd.weight".to_string(),
            })?;
        if hidden_size == 0 || position_tensor.numel() % hidden_size != 0 {
            return Err(VisionError::InvalidConfig {
                field: "v.position_embd.weight",
                message: "position embedding length is not divisible by hidden_size".to_string(),
            });
        }
        let position_rows = position_tensor.numel() / hidden_size;
        let position_side =
            integer_sqrt(position_rows).ok_or_else(|| VisionError::InvalidConfig {
                field: "v.position_embd.weight",
                message: format!("position rows {position_rows} is not a square"),
            })?;
        let projector_hidden_size = model
            .tensor_metadata("mm.0.bias")
            .ok_or_else(|| VisionError::MissingTensor {
                name: "mm.0.bias".to_string(),
            })?
            .numel();
        let max_patches = 4096usize.max(position_side.saturating_mul(position_side));
        let config = Self {
            depth,
            hidden_size,
            num_heads,
            intermediate_size,
            patch_size,
            temporal_patch_size: 2,
            spatial_merge_size,
            position_side,
            projector_hidden_size,
            projection_dim,
            layer_norm_epsilon,
            image_mean,
            image_std,
            max_patches,
        };
        config.validate()?;
        Ok(config)
    }
}

fn validate_weights(
    config: &Qwen4VisionConfig,
    weights: &Qwen4VisionWeights,
) -> Result<(), VisionError> {
    let dim = config.hidden_size;
    let patch_values = config.patch_values();
    check_len(
        "patch_proj",
        weights.patch_proj.len(),
        checked_mul("patch_proj", dim, patch_values)?,
    )?;
    check_len("patch_bias", weights.patch_bias.len(), dim)?;
    check_len(
        "position_embedding",
        weights.position_embedding.len(),
        checked_mul(
            "position_embedding",
            checked_mul("position_rows", config.position_side, config.position_side)?,
            dim,
        )?,
    )?;
    check_len("blocks", weights.blocks.len(), config.depth)?;
    for (layer, block) in weights.blocks.iter().enumerate() {
        let prefix = format!("blocks[{layer}]");
        let qkv_width = 3 * dim;
        check_len(&format!("{prefix}.ln1_weight"), block.ln1_weight.len(), dim)?;
        check_len(&format!("{prefix}.ln1_bias"), block.ln1_bias.len(), dim)?;
        check_len(&format!("{prefix}.ln2_weight"), block.ln2_weight.len(), dim)?;
        check_len(&format!("{prefix}.ln2_bias"), block.ln2_bias.len(), dim)?;
        check_len(
            &format!("{prefix}.qkv_weight"),
            block.qkv_weight.len(),
            checked_mul("qkv_weight", qkv_width, dim)?,
        )?;
        check_len(
            &format!("{prefix}.qkv_bias"),
            block.qkv_bias.len(),
            qkv_width,
        )?;
        check_len(
            &format!("{prefix}.attn_out_weight"),
            block.attn_out_weight.len(),
            checked_mul("attn_out_weight", dim, dim)?,
        )?;
        check_len(
            &format!("{prefix}.attn_out_bias"),
            block.attn_out_bias.len(),
            dim,
        )?;
        check_len(
            &format!("{prefix}.ffn_up_weight"),
            block.ffn_up_weight.len(),
            checked_mul("ffn_up_weight", config.intermediate_size, dim)?,
        )?;
        check_len(
            &format!("{prefix}.ffn_up_bias"),
            block.ffn_up_bias.len(),
            config.intermediate_size,
        )?;
        check_len(
            &format!("{prefix}.ffn_down_weight"),
            block.ffn_down_weight.len(),
            checked_mul("ffn_down_weight", dim, config.intermediate_size)?,
        )?;
        check_len(
            &format!("{prefix}.ffn_down_bias"),
            block.ffn_down_bias.len(),
            dim,
        )?;
    }
    check_len("merger_norm_weight", weights.merger_norm_weight.len(), dim)?;
    check_len("merger_norm_bias", weights.merger_norm_bias.len(), dim)?;
    check_len(
        "projector_fc1_weight",
        weights.projector_fc1_weight.len(),
        checked_mul(
            "projector_fc1_weight",
            config.projector_hidden_size,
            config.merged_dim(),
        )?,
    )?;
    check_len(
        "projector_fc1_bias",
        weights.projector_fc1_bias.len(),
        config.projector_hidden_size,
    )?;
    check_len(
        "projector_fc2_weight",
        weights.projector_fc2_weight.len(),
        checked_mul(
            "projector_fc2_weight",
            config.projection_dim,
            config.projector_hidden_size,
        )?,
    )?;
    check_len(
        "projector_fc2_bias",
        weights.projector_fc2_bias.len(),
        config.projection_dim,
    )?;
    Ok(())
}

fn load_tensor(model: &Model, name: &str, expected: usize) -> Result<Vec<f32>, VisionError> {
    if let Some(tensor) = model.tensor(name) {
        let actual = tensor.numel();
        if actual != expected {
            return Err(VisionError::ShapeMismatch {
                what: name.to_string(),
                expected,
                actual,
            });
        }
        let values = tensor
            .dequantize_to_f32()
            .map_err(|error| VisionError::Tensor {
                name: name.to_string(),
                message: error.to_string(),
            })?
            .into_vec();
        ensure_finite(name, &values)?;
        return Ok(values);
    }
    let metadata = model
        .tensor_metadata(name)
        .ok_or_else(|| VisionError::MissingTensor {
            name: name.to_string(),
        })?;
    let actual = metadata.numel();
    if actual != expected {
        return Err(VisionError::ShapeMismatch {
            what: name.to_string(),
            expected,
            actual,
        });
    }
    let raw = model
        .read_gguf_raw(name)
        .map_err(|error| VisionError::Tensor {
            name: name.to_string(),
            message: error.to_string(),
        })?;
    let tensor = Tensor::new(metadata.dtype, metadata.shape.clone(), raw).map_err(|error| {
        VisionError::Tensor {
            name: name.to_string(),
            message: error.to_string(),
        }
    })?;
    let values = tensor
        .dequantize_to_f32()
        .map_err(|error| VisionError::Tensor {
            name: name.to_string(),
            message: error.to_string(),
        })?
        .into_vec();
    ensure_finite(name, &values)?;
    Ok(values)
}

fn metadata_value<'a>(
    model: &'a Model,
    key: &str,
) -> Result<&'a bitinf_control::gguf::GgufValue, VisionError> {
    model
        .metadata()
        .get(key)
        .ok_or_else(|| VisionError::MissingMetadata {
            key: key.to_string(),
        })
}

fn metadata_u64(model: &Model, key: &str) -> Result<u64, VisionError> {
    metadata_value(model, key)?
        .as_u64()
        .ok_or_else(|| VisionError::InvalidConfig {
            field: "metadata",
            message: format!("{key} must be an unsigned integer"),
        })
}

fn metadata_usize(model: &Model, key: &str) -> Result<usize, VisionError> {
    usize::try_from(metadata_u64(model, key)?).map_err(|_| VisionError::SizeOverflow {
        what: "vision_metadata",
    })
}

fn metadata_f32(model: &Model, key: &str) -> Result<f32, VisionError> {
    let value = metadata_value(model, key)?
        .as_f64()
        .ok_or_else(|| VisionError::InvalidConfig {
            field: "metadata",
            message: format!("{key} must be a floating-point value"),
        })?;
    Ok(value as f32)
}

fn metadata_bool(model: &Model, key: &str) -> Result<bool, VisionError> {
    metadata_value(model, key)?
        .as_bool()
        .ok_or_else(|| VisionError::InvalidConfig {
            field: "metadata",
            message: format!("{key} must be a bool"),
        })
}

fn metadata_str(model: &Model, key: &str) -> Result<String, VisionError> {
    metadata_value(model, key)?
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| VisionError::InvalidConfig {
            field: "metadata",
            message: format!("{key} must be a string"),
        })
}

fn metadata_f32_array3(model: &Model, key: &str) -> Result<[f32; 3], VisionError> {
    let array =
        metadata_value(model, key)?
            .as_array()
            .ok_or_else(|| VisionError::InvalidConfig {
                field: "metadata",
                message: format!("{key} must be a float array"),
            })?;
    let values = match array {
        GgufArray::Float32(values) => values.clone(),
        GgufArray::Float64(values) => values.iter().map(|&value| value as f32).collect(),
        _ => {
            return Err(VisionError::InvalidConfig {
                field: "metadata",
                message: format!("{key} must be a float array"),
            });
        }
    };
    if values.len() != 3 {
        return Err(VisionError::InvalidConfig {
            field: "metadata",
            message: format!("{key} must have three elements, got {}", values.len()),
        });
    }
    Ok([values[0], values[1], values[2]])
}

fn integer_sqrt(value: usize) -> Option<usize> {
    let mut root = (value as f64).sqrt() as usize;
    while root.saturating_mul(root) > value {
        root -= 1;
    }
    while (root + 1).saturating_mul(root + 1) <= value {
        root += 1;
    }
    (root * root == value).then_some(root)
}

fn patch_coords(index: usize, patch_cols: usize, merge: usize) -> (usize, usize) {
    let blocks_per_row = patch_cols / merge;
    let merge2 = merge * merge;
    let block = index / merge2;
    let within = index % merge2;
    let block_row = block / blocks_per_row;
    let block_col = block % blocks_per_row;
    let dy = within / merge;
    let dx = within % merge;
    (block_row * merge + dy, block_col * merge + dx)
}

fn add_position_embedding(
    x: &mut [f32],
    position: &[f32],
    config: &Qwen4VisionConfig,
    patch_rows: usize,
    patch_cols: usize,
) -> Result<(), VisionError> {
    let dim = config.hidden_size;
    let side = config.position_side;
    let merge = config.spatial_merge_size;
    if side == 0 {
        return Err(VisionError::InvalidConfig {
            field: "position_side",
            message: "must be positive".to_string(),
        });
    }
    let lin = |index: usize, count: usize| -> (usize, usize, f64) {
        let coordinate = if count > 1 {
            index as f64 * ((side - 1) as f64 / (count - 1) as f64)
        } else {
            0.0
        };
        let low = coordinate.floor() as usize;
        let high = (low + 1).min(side - 1);
        (low, high, coordinate - low as f64)
    };
    let patch_count = patch_rows * patch_cols;
    for index in 0..patch_count {
        let (row, col) = patch_coords(index, patch_cols, merge);
        let (hf, hc, dh) = lin(row, patch_rows);
        let (wf, wc, dw) = lin(col, patch_cols);
        let w11 = (dh * dw) as f32;
        let w10 = (dh - dh * dw) as f32;
        let w01 = (dw - dh * dw) as f32;
        let w00 = (1.0 - dh - (dw - dh * dw)) as f32;
        let p00 = (hf * side + wf) * dim;
        let p01 = (hf * side + wc) * dim;
        let p10 = (hc * side + wf) * dim;
        let p11 = (hc * side + wc) * dim;
        let target = index * dim;
        for d in 0..dim {
            x[target + d] += position[p00 + d] * w00
                + position[p01 + d] * w01
                + position[p10 + d] * w10
                + position[p11 + d] * w11;
        }
    }
    Ok(())
}

fn linear_rows(
    input: &[f32],
    rows: usize,
    input_dim: usize,
    weight: &[f32],
    output_dim: usize,
    bias: &[f32],
    output: &mut [f32],
) -> Result<(), VisionError> {
    check_len(
        "linear_input",
        input.len(),
        checked_mul("linear_input", rows, input_dim)?,
    )?;
    check_len(
        "linear_output",
        output.len(),
        checked_mul("linear_output", rows, output_dim)?,
    )?;
    check_len(
        "linear_weight",
        weight.len(),
        checked_mul("linear_weight", output_dim, input_dim)?,
    )?;
    check_len("linear_bias", bias.len(), output_dim)?;
    for row in 0..rows {
        let source = &input[row * input_dim..(row + 1) * input_dim];
        let destination = &mut output[row * output_dim..(row + 1) * output_dim];
        for index in 0..output_dim {
            let weight_row = &weight[index * input_dim..(index + 1) * input_dim];
            let mut sum = 0.0f32;
            for (&w, &x) in weight_row.iter().zip(source) {
                sum += w * x;
            }
            destination[index] = sum + bias[index];
        }
    }
    Ok(())
}

fn layer_norm_rows(
    input: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<Vec<f32>, VisionError> {
    check_len(
        "layer_norm_input",
        input.len(),
        checked_mul("layer_norm_input", rows, dim)?,
    )?;
    check_len("layer_norm_weight", weight.len(), dim)?;
    check_len("layer_norm_bias", bias.len(), dim)?;
    let mut output = alloc_zeroed_f32("layer_norm_output", rows * dim)?;
    for row in 0..rows {
        let source = &input[row * dim..(row + 1) * dim];
        let mean = source.iter().sum::<f32>() / dim as f32;
        let variance = source
            .iter()
            .map(|&value| (value - mean) * (value - mean))
            .sum::<f32>()
            / dim as f32;
        let inv = 1.0f32 / (variance + eps).sqrt();
        let destination = &mut output[row * dim..(row + 1) * dim];
        for index in 0..dim {
            destination[index] = (source[index] - mean) * inv * weight[index] + bias[index];
        }
    }
    Ok(output)
}

fn gelu_tanh(value: f32) -> f32 {
    0.5f32
        * value
        * (1.0f32 + (0.797_884_6f32 * (value + 0.044715f32 * value * value * value)).tanh())
}

fn erf_approx(value: f64) -> f64 {
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    let x = value.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let polynomial = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - polynomial * (-x * x).exp())
}

fn gelu_erf(value: f32) -> f32 {
    let value64 = f64::from(value);
    0.5f32 * value * (1.0 + erf_approx(value64 * std::f64::consts::FRAC_1_SQRT_2) as f32)
}

fn checked_mul(what: &'static str, left: usize, right: usize) -> Result<usize, VisionError> {
    left.checked_mul(right)
        .ok_or(VisionError::SizeOverflow { what })
}

fn check_len(what: &str, actual: usize, expected: usize) -> Result<(), VisionError> {
    if actual != expected {
        return Err(VisionError::ShapeMismatch {
            what: what.to_string(),
            expected,
            actual,
        });
    }
    Ok(())
}

fn ensure_finite(what: &str, values: &[f32]) -> Result<(), VisionError> {
    if let Some((index, _)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(VisionError::NonFinite {
            what: what.to_string(),
            index,
        });
    }
    Ok(())
}

fn alloc_zeroed_f32(what: &'static str, elements: usize) -> Result<Vec<f32>, VisionError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| VisionError::AllocationFailed { what, elements })?;
    values.resize(elements, 0.0);
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;

    fn tiny_config() -> Qwen4VisionConfig {
        Qwen4VisionConfig {
            depth: 1,
            hidden_size: 8,
            num_heads: 2,
            intermediate_size: 12,
            patch_size: 2,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            position_side: 2,
            projector_hidden_size: 6,
            projection_dim: 5,
            layer_norm_epsilon: 1.0e-6,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            max_patches: 16,
        }
    }

    fn deterministic_values(label: &str, count: usize) -> Vec<f32> {
        let seed = label.bytes().fold(11u32, |state, byte| {
            state.wrapping_mul(31).wrapping_add(u32::from(byte))
        });
        (0..count)
            .map(|index| {
                let value = (seed.wrapping_add(index as u32 * 37) % 19) as i32 - 9;
                (value as f32 + 0.25) * 0.05
            })
            .collect()
    }

    fn deterministic_weights(config: &Qwen4VisionConfig) -> Qwen4VisionWeights {
        let dim = config.hidden_size;
        let pv = config.patch_values();
        let mut blocks = Vec::new();
        for _ in 0..config.depth {
            blocks.push(Qwen4VisionBlockWeights {
                ln1_weight: deterministic_values("ln1_w", dim),
                ln1_bias: deterministic_values("ln1_b", dim),
                ln2_weight: deterministic_values("ln2_w", dim),
                ln2_bias: deterministic_values("ln2_b", dim),
                qkv_weight: deterministic_values("qkv_w", 3 * dim * dim),
                qkv_bias: deterministic_values("qkv_b", 3 * dim),
                attn_out_weight: deterministic_values("out_w", dim * dim),
                attn_out_bias: deterministic_values("out_b", dim),
                ffn_up_weight: deterministic_values("up_w", config.intermediate_size * dim),
                ffn_up_bias: deterministic_values("up_b", config.intermediate_size),
                ffn_down_weight: deterministic_values("down_w", dim * config.intermediate_size),
                ffn_down_bias: deterministic_values("down_b", dim),
            });
        }
        Qwen4VisionWeights {
            patch_proj: deterministic_values("patch_w", dim * pv),
            patch_bias: deterministic_values("patch_b", dim),
            position_embedding: deterministic_values(
                "position",
                config.position_side * config.position_side * dim,
            ),
            blocks,
            merger_norm_weight: deterministic_values("merger_w", dim),
            merger_norm_bias: deterministic_values("merger_b", dim),
            projector_fc1_weight: deterministic_values(
                "fc1_w",
                config.projector_hidden_size * config.merged_dim(),
            ),
            projector_fc1_bias: deterministic_values("fc1_b", config.projector_hidden_size),
            projector_fc2_weight: deterministic_values(
                "fc2_w",
                config.projection_dim * config.projector_hidden_size,
            ),
            projector_fc2_bias: deterministic_values("fc2_b", config.projection_dim),
        }
    }

    #[test]
    fn config_rejects_unsupported_and_invalid_shapes() {
        let mut config = tiny_config();
        config.spatial_merge_size = 1;
        assert!(matches!(
            Qwen4Vision::new(config),
            Err(VisionError::UnsupportedVariant {
                feature: "spatial_merge_size",
                ..
            })
        ));
        let mut config = tiny_config();
        config.temporal_patch_size = 1;
        assert!(matches!(
            Qwen4Vision::new(config),
            Err(VisionError::UnsupportedVariant {
                feature: "temporal_patch_size",
                ..
            })
        ));
        let mut config = tiny_config();
        config.num_heads = 3;
        assert!(matches!(
            Qwen4Vision::new(config),
            Err(VisionError::InvalidConfig {
                field: "hidden_size",
                ..
            })
        ));
        let mut config = tiny_config();
        config.hidden_size = 6;
        config.num_heads = 1;
        assert!(matches!(
            Qwen4Vision::new(config),
            Err(VisionError::InvalidConfig {
                field: "hidden_size",
                ..
            })
        ));
    }

    #[test]
    fn patchify_rgb_matches_reference_order_and_temporal_duplication() {
        let config = tiny_config();
        let vision = Qwen4Vision::new(config.clone()).unwrap();
        let width = 4usize;
        let height = 4usize;
        let rgb: Vec<u8> = (0..width * height * 3)
            .map(|index| ((index * 37 + 11) % 256) as u8)
            .collect();
        let prepared = vision.prepare_patches_rgb(&rgb, width, height).unwrap();
        assert_eq!(prepared.patch_rows, 2);
        assert_eq!(prepared.patch_cols, 2);
        let pv = config.patch_values();
        assert_eq!(prepared.patches.len(), 4 * pv);
        let patch_area = config.patch_size * config.patch_size;
        let channel_stride = config.temporal_patch_size * patch_area;
        for dy in 0..2 {
            for dx in 0..2 {
                let patch = dy * 2 + dx;
                for channel in 0..3 {
                    for py in 0..2 {
                        for px in 0..2 {
                            let y = dy * 2 + py;
                            let x = dx * 2 + px;
                            let raw = rgb[(y * width + x) * 3 + channel] as f32;
                            let normalized = (raw / 255.0 - 0.5) / 0.5;
                            let base = patch * pv + channel * channel_stride + py * 2 + px;
                            assert_eq!(prepared.patches[base], normalized);
                            assert_eq!(prepared.patches[base + patch_area], normalized);
                        }
                    }
                }
            }
        }
        let output = vision
            .encode_rgb(&deterministic_weights(&config), &rgb, width, height)
            .unwrap();
        assert_eq!(output.patch_rows, 2);
        assert_eq!(output.patch_cols, 2);
        assert_eq!(output.merged_rows, 1);
        assert_eq!(output.merged_cols, 1);
        assert_eq!(output.tokens.len(), config.projection_dim);
        assert!(matches!(
            vision.prepare_patches_rgb(&rgb, 3, 4),
            Err(VisionError::InvalidInput { .. })
        ));
        assert!(matches!(
            vision.prepare_patches_rgb(&rgb[..10], width, height),
            Err(VisionError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn tiny_encoder_matches_independent_scalar_reference() {
        let config = tiny_config();
        let vision = Qwen4Vision::new(config.clone()).unwrap();
        let weights = deterministic_weights(&config);
        let patch_rows = 4usize;
        let patch_cols = 2usize;
        let patches =
            deterministic_values("patches", patch_rows * patch_cols * config.patch_values());
        let actual = vision
            .encode_patches(&weights, &patches, patch_rows, patch_cols)
            .unwrap();
        assert_eq!(actual.merged_rows, 2);
        assert_eq!(actual.merged_cols, 1);
        assert_eq!(actual.tokens.len(), 2 * config.projection_dim);
        let expected = reference_encode(&config, &weights, &patches, patch_rows, patch_cols);
        for (index, (actual, expected)) in actual.tokens.iter().zip(&expected).enumerate() {
            let difference = (f64::from(*actual) - *expected).abs();
            assert!(
                difference < 2e-4,
                "vision output[{index}]: actual={actual} expected={expected} diff={difference}"
            );
        }
        let positions = actual.qwen_mrope_positions(7);
        assert_eq!(positions.t, vec![7, 7]);
        assert_eq!(positions.h, vec![7, 8]);
        assert_eq!(positions.w, vec![7, 7]);
        assert_eq!(positions.next_position, 9);
        assert_eq!(
            actual.token_row(1, 0, config.projection_dim).unwrap(),
            &actual.tokens[5..10]
        );
    }

    #[allow(clippy::needless_range_loop)]
    fn reference_encode(
        config: &Qwen4VisionConfig,
        weights: &Qwen4VisionWeights,
        patches: &[f32],
        patch_rows: usize,
        patch_cols: usize,
    ) -> Vec<f64> {
        let patch_count = patch_rows * patch_cols;
        let dim = config.hidden_size;
        let heads = config.num_heads;
        let head_dim = config.head_dim();
        let pv = config.patch_values();
        let linear = |input: &[Vec<f64>],
                      weight: &[f32],
                      in_dim: usize,
                      out_dim: usize,
                      bias: &[f32]|
         -> Vec<Vec<f64>> {
            let mut out = vec![vec![0.0; out_dim]; input.len()];
            for (row, input_row) in input.iter().enumerate() {
                for o in 0..out_dim {
                    let mut sum = f64::from(bias[o]);
                    for k in 0..in_dim {
                        sum += input_row[k] * f64::from(weight[o * in_dim + k]);
                    }
                    out[row][o] = sum;
                }
            }
            out
        };
        let layer_norm = |input: &[Vec<f64>], weight: &[f32], bias: &[f32]| -> Vec<Vec<f64>> {
            input
                .iter()
                .map(|row| {
                    let mean = row.iter().sum::<f64>() / row.len() as f64;
                    let var =
                        row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / row.len() as f64;
                    let inv = 1.0 / (var + f64::from(config.layer_norm_epsilon)).sqrt();
                    (0..row.len())
                        .map(|i| (row[i] - mean) * inv * f64::from(weight[i]) + f64::from(bias[i]))
                        .collect()
                })
                .collect()
        };
        let gelu_tanh64 =
            |x: f64| 0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh());
        let gelu_erf64 = |x: f64| 0.5 * x * (1.0 + erf_approx(x * std::f64::consts::FRAC_1_SQRT_2));

        let mut x = linear(
            &patches
                .chunks_exact(pv)
                .map(|row| row.iter().map(|&v| f64::from(v)).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            &weights.patch_proj,
            pv,
            dim,
            &weights.patch_bias,
        );
        let side = config.position_side;
        let merge = config.spatial_merge_size;
        for index in 0..patch_count {
            let (row, col) = patch_coords(index, patch_cols, merge);
            let lin = |i: usize, n: usize| -> (usize, usize, f64) {
                let coordinate = if n > 1 {
                    i as f64 * ((side - 1) as f64 / (n - 1) as f64)
                } else {
                    0.0
                };
                let low = coordinate.floor() as usize;
                (low, (low + 1).min(side - 1), coordinate - low as f64)
            };
            let (hf, hc, dh) = lin(row, patch_rows);
            let (wf, wc, dw) = lin(col, patch_cols);
            let weights4 = [
                (1.0 - dh - (dw - dh * dw), (hf * side + wf) * dim),
                (dw - dh * dw, (hf * side + wc) * dim),
                (dh - dh * dw, (hc * side + wf) * dim),
                (dh * dw, (hc * side + wc) * dim),
            ];
            for d in 0..dim {
                let mut sum = x[index][d];
                for &(weight, offset) in &weights4 {
                    sum += f64::from(weights.position_embedding[offset + d]) * weight;
                }
                x[index][d] = sum;
            }
        }
        let half = head_dim / 2;
        let frequency_count = half / 2;
        let mut rows_coords = Vec::new();
        let mut cols_coords = Vec::new();
        for index in 0..patch_count {
            let (row, col) = patch_coords(index, patch_cols, merge);
            rows_coords.push(row);
            cols_coords.push(col);
        }
        for layer in 0..config.depth {
            let block = &weights.blocks[layer];
            let normed = layer_norm(&x, &block.ln1_weight, &block.ln1_bias);
            let mut qkv = linear(&normed, &block.qkv_weight, dim, 3 * dim, &block.qkv_bias);
            for token in 0..patch_count {
                for part in 0..2 {
                    for head in 0..heads {
                        let base = part * dim + head * head_dim;
                        for j in 0..half {
                            let position = if j < frequency_count {
                                rows_coords[token]
                            } else {
                                cols_coords[token]
                            };
                            let f = j % frequency_count;
                            let inv = 1.0 / 10_000.0f64.powf((2 * f) as f64 / half as f64);
                            let angle = position as f64 * inv;
                            let (cosine, sine) = (angle.cos(), angle.sin());
                            let a = qkv[token][base + j];
                            let b = qkv[token][base + j + half];
                            qkv[token][base + j] = a * cosine - b * sine;
                            qkv[token][base + j + half] = b * cosine + a * sine;
                        }
                    }
                }
            }
            let scale = 1.0 / (head_dim as f64).sqrt();
            let mut attention = vec![vec![0.0; dim]; patch_count];
            for head in 0..heads {
                for query in 0..patch_count {
                    let mut scores = Vec::with_capacity(patch_count);
                    for key in 0..patch_count {
                        let mut dot = 0.0;
                        for d in 0..head_dim {
                            dot += qkv[query][head * head_dim + d]
                                * qkv[key][dim + head * head_dim + d];
                        }
                        scores.push(dot * scale);
                    }
                    let max = scores.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
                    let exp: Vec<f64> = scores.iter().map(|v| (v - max).exp()).collect();
                    let sum: f64 = exp.iter().sum();
                    for (key, &weight) in exp.iter().enumerate() {
                        let weight = weight / sum;
                        for d in 0..head_dim {
                            attention[query][head * head_dim + d] +=
                                weight * qkv[key][2 * dim + head * head_dim + d];
                        }
                    }
                }
            }
            let projected = linear(
                &attention,
                &block.attn_out_weight,
                dim,
                dim,
                &block.attn_out_bias,
            );
            for token in 0..patch_count {
                for d in 0..dim {
                    x[token][d] += projected[token][d];
                }
            }
            let normed = layer_norm(&x, &block.ln2_weight, &block.ln2_bias);
            let mut mlp = linear(
                &normed,
                &block.ffn_up_weight,
                dim,
                config.intermediate_size,
                &block.ffn_up_bias,
            );
            for row in &mut mlp {
                for value in row {
                    *value = gelu_tanh64(*value);
                }
            }
            let down = linear(
                &mlp,
                &block.ffn_down_weight,
                config.intermediate_size,
                dim,
                &block.ffn_down_bias,
            );
            for token in 0..patch_count {
                for d in 0..dim {
                    x[token][d] += down[token][d];
                }
            }
        }
        let normed = layer_norm(&x, &weights.merger_norm_weight, &weights.merger_norm_bias);
        let merge2 = merge * merge;
        let merged_dim = config.merged_dim();
        let tokens = patch_count / merge2;
        let mut merged = vec![vec![0.0; merged_dim]; tokens];
        for token in 0..tokens {
            for inner in 0..merge2 {
                merged[token][inner * dim..(inner + 1) * dim]
                    .copy_from_slice(&normed[token * merge2 + inner]);
            }
        }
        let mut projector = linear(
            &merged,
            &weights.projector_fc1_weight,
            merged_dim,
            config.projector_hidden_size,
            &weights.projector_fc1_bias,
        );
        for row in &mut projector {
            for value in row {
                *value = gelu_erf64(*value);
            }
        }
        let projected = linear(
            &projector,
            &weights.projector_fc2_weight,
            config.projector_hidden_size,
            config.projection_dim,
            &weights.projector_fc2_bias,
        );
        projected.into_iter().flatten().collect()
    }

    fn push_string(buffer: &mut Vec<u8>, value: &str) {
        buffer.extend_from_slice(&(value.len() as u64).to_le_bytes());
        buffer.extend_from_slice(value.as_bytes());
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    struct GgufBuilder {
        metadata: Vec<u8>,
        metadata_count: u64,
        tensors: Vec<(String, Vec<u64>, Vec<u8>)>,
    }

    impl GgufBuilder {
        fn new() -> Self {
            Self {
                metadata: Vec::new(),
                metadata_count: 0,
                tensors: Vec::new(),
            }
        }

        fn key(&mut self, key: &str) {
            push_string(&mut self.metadata, key);
            self.metadata_count += 1;
        }

        fn metadata_str(mut self, key: &str, value: &str) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&8u32.to_le_bytes());
            push_string(&mut self.metadata, value);
            self
        }

        fn metadata_u32(mut self, key: &str, value: u32) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&4u32.to_le_bytes());
            self.metadata.extend_from_slice(&value.to_le_bytes());
            self
        }

        fn metadata_f32(mut self, key: &str, value: f32) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&6u32.to_le_bytes());
            self.metadata.extend_from_slice(&value.to_le_bytes());
            self
        }

        fn metadata_bool(mut self, key: &str, value: bool) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&7u32.to_le_bytes());
            self.metadata.push(u8::from(value));
            self
        }

        fn metadata_f32_array(mut self, key: &str, values: &[f32]) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&9u32.to_le_bytes());
            self.metadata.extend_from_slice(&6u32.to_le_bytes());
            self.metadata
                .extend_from_slice(&(values.len() as u64).to_le_bytes());
            self.metadata.extend_from_slice(&f32_bytes(values));
            self
        }

        fn metadata_bool_array(mut self, key: &str, values: &[bool]) -> Self {
            self.key(key);
            self.metadata.extend_from_slice(&9u32.to_le_bytes());
            self.metadata.extend_from_slice(&7u32.to_le_bytes());
            self.metadata
                .extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                self.metadata.push(u8::from(*value));
            }
            self
        }

        fn tensor(mut self, name: &str, dims: &[u64], data: Vec<u8>) -> Self {
            self.tensors.push((name.to_string(), dims.to_vec(), data));
            self
        }

        fn matrix(mut self, name: &str, rows: usize, cols: usize, values: &[f32]) -> Self {
            assert_eq!(values.len(), rows * cols, "{name} matrix values");
            self.tensors.push((
                name.to_string(),
                vec![cols as u64, rows as u64],
                f32_bytes(values),
            ));
            self
        }

        fn vector(mut self, name: &str, values: &[f32]) -> Self {
            self.tensors.push((
                name.to_string(),
                vec![values.len() as u64],
                f32_bytes(values),
            ));
            self
        }

        fn build(self) -> Vec<u8> {
            let mut header = Vec::new();
            header.extend_from_slice(b"GGUF");
            header.extend_from_slice(&3u32.to_le_bytes());
            header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            header.extend_from_slice(&self.metadata_count.to_le_bytes());
            header.extend_from_slice(&self.metadata);
            let mut payload = Vec::new();
            let mut offsets = Vec::new();
            for (_, _, data) in &self.tensors {
                offsets.push(payload.len() as u64);
                payload.extend_from_slice(data);
            }
            for ((name, dims, _), offset) in self.tensors.iter().zip(offsets) {
                push_string(&mut header, name);
                header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for dim in dims {
                    header.extend_from_slice(&dim.to_le_bytes());
                }
                header.extend_from_slice(&0u32.to_le_bytes());
                header.extend_from_slice(&offset.to_le_bytes());
            }
            let data_offset = header.len().div_ceil(32) * 32;
            header.resize(data_offset, 0);
            header.extend_from_slice(&payload);
            header
        }
    }

    fn tiny_mmproj_bytes() -> Vec<u8> {
        let dim = 8usize;
        let heads = 2usize;
        let ffn = 12usize;
        let patch = 2usize;
        let mid = 6usize;
        let out_dim = 5usize;
        let pos_side = 2usize;
        let pv_temporal = 3 * patch * patch;
        let mut builder = GgufBuilder::new()
            .metadata_str("general.architecture", "clip")
            .metadata_str("general.type", "mmproj")
            .metadata_bool("clip.has_vision_encoder", true)
            .metadata_str("clip.projector_type", "qwen3vl_merger")
            .metadata_bool("clip.use_gelu", true)
            .metadata_u32("clip.vision.block_count", 1)
            .metadata_u32("clip.vision.embedding_length", dim as u32)
            .metadata_u32("clip.vision.attention.head_count", heads as u32)
            .metadata_u32("clip.vision.feed_forward_length", ffn as u32)
            .metadata_u32("clip.vision.patch_size", patch as u32)
            .metadata_u32("clip.vision.spatial_merge_size", 2)
            .metadata_u32("clip.vision.projection_dim", out_dim as u32)
            .metadata_u32("clip.vision.image_size", 4)
            .metadata_f32("clip.vision.attention.layer_norm_epsilon", 1.0e-6)
            .metadata_f32_array("clip.vision.image_mean", &[0.5, 0.5, 0.5])
            .metadata_f32_array("clip.vision.image_std", &[0.5, 0.5, 0.5])
            .metadata_bool_array("clip.vision.is_deepstack_layers", &[false]);
        let w0 = deterministic_values("patch_w0", dim * pv_temporal);
        let w1 = deterministic_values("patch_w1", dim * pv_temporal);
        // [D, 3, P, P] logical row-major => wire dims [P, P, 3, D].
        builder = builder
            .tensor(
                "v.patch_embd.weight",
                &[patch as u64, patch as u64, 3, dim as u64],
                f32_bytes(&w0),
            )
            .tensor(
                "v.patch_embd.weight.1",
                &[patch as u64, patch as u64, 3, dim as u64],
                f32_bytes(&w1),
            )
            .vector("v.patch_embd.bias", &deterministic_values("patch_b", dim))
            .matrix(
                "v.position_embd.weight",
                pos_side * pos_side,
                dim,
                &deterministic_values("pos", pos_side * pos_side * dim),
            )
            .vector("v.post_ln.weight", &deterministic_values("post_w", dim))
            .vector("v.post_ln.bias", &deterministic_values("post_b", dim))
            .matrix(
                "mm.0.weight",
                mid,
                dim * 4,
                &deterministic_values("mm0_w", mid * dim * 4),
            )
            .vector("mm.0.bias", &deterministic_values("mm0_b", mid))
            .matrix(
                "mm.2.weight",
                out_dim,
                mid,
                &deterministic_values("mm2_w", out_dim * mid),
            )
            .vector("mm.2.bias", &deterministic_values("mm2_b", out_dim))
            .vector("v.blk.0.ln1.weight", &deterministic_values("ln1_w", dim))
            .vector("v.blk.0.ln1.bias", &deterministic_values("ln1_b", dim))
            .vector("v.blk.0.ln2.weight", &deterministic_values("ln2_w", dim))
            .vector("v.blk.0.ln2.bias", &deterministic_values("ln2_b", dim))
            .matrix(
                "v.blk.0.attn_qkv.weight",
                3 * dim,
                dim,
                &deterministic_values("qkv_w", 3 * dim * dim),
            )
            .vector(
                "v.blk.0.attn_qkv.bias",
                &deterministic_values("qkv_b", 3 * dim),
            )
            .matrix(
                "v.blk.0.attn_out.weight",
                dim,
                dim,
                &deterministic_values("out_w", dim * dim),
            )
            .vector("v.blk.0.attn_out.bias", &deterministic_values("out_b", dim))
            .matrix(
                "v.blk.0.ffn_up.weight",
                ffn,
                dim,
                &deterministic_values("up_w", ffn * dim),
            )
            .vector("v.blk.0.ffn_up.bias", &deterministic_values("up_b", ffn))
            .matrix(
                "v.blk.0.ffn_down.weight",
                dim,
                ffn,
                &deterministic_values("down_w", dim * ffn),
            )
            .vector(
                "v.blk.0.ffn_down.bias",
                &deterministic_values("down_b", dim),
            );
        let bytes = builder.build();
        // Keep the known temporal values used by the loader parity check.
        let _ = (w0, w1);
        bytes
    }

    fn tiny_main_bytes() -> Vec<u8> {
        GgufBuilder::new()
            .metadata_str("general.architecture", "demo")
            .metadata_u32("demo.embedding_length", 8)
            .metadata_u32("demo.block_count", 1)
            .metadata_u32("demo.attention.head_count", 2)
            .metadata_u32("demo.attention.key_length", 4)
            .metadata_u32("demo.attention.value_length", 4)
            .metadata_u32("demo.rope.dimension_count", 4)
            .metadata_f32("demo.rope.freq_base", 10_000.0)
            .vector("token_embd.weight", &deterministic_values("main_embed", 8))
            .build()
    }

    #[test]
    fn loader_reads_mmproj_config_weights_and_patch_temporal_layout() {
        let main_path = std::env::temp_dir().join(format!(
            "bitinf_qwen4_vision_main_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mmproj_path = main_path.with_file_name(format!(
            "bitinf_qwen4_vision_mmproj_{}.gguf",
            std::process::id()
        ));
        std::fs::write(&main_path, tiny_main_bytes()).unwrap();
        std::fs::write(&mmproj_path, tiny_mmproj_bytes()).unwrap();
        let model =
            Model::open(ModelConfig::new(&main_path).with_mmproj_path(&mmproj_path)).unwrap();
        let projector = model.projector().unwrap();
        assert_eq!(projector.role(), ModelRole::Projector);
        let config = Qwen4VisionConfig::from_model(projector).unwrap();
        assert_eq!(config.depth, 1);
        assert_eq!(config.hidden_size, 8);
        assert_eq!(config.num_heads, 2);
        assert_eq!(config.intermediate_size, 12);
        assert_eq!(config.patch_size, 2);
        assert_eq!(config.temporal_patch_size, 2);
        assert_eq!(config.spatial_merge_size, 2);
        assert_eq!(config.position_side, 2);
        assert_eq!(config.projector_hidden_size, 6);
        assert_eq!(config.projection_dim, 5);
        let weights = Qwen4VisionWeights::from_model(projector, &config).unwrap();
        assert_eq!(weights.blocks.len(), 1);
        // Temporal layout: [C, T, P, P], with T=0 from .weight and T=1 from .weight.1.
        let pv_temporal = 3 * 2 * 2;
        let pv_all = 3 * 2 * 2 * 2;
        let w0 = deterministic_values("patch_w0", 8 * pv_temporal);
        let w1 = deterministic_values("patch_w1", 8 * pv_temporal);
        for channel in 0..3 {
            assert_eq!(weights.patch_proj[(channel * 2) * 4], w0[channel * 4]);
            assert_eq!(weights.patch_proj[(channel * 2 + 1) * 4], w1[channel * 4]);
        }
        assert_eq!(weights.patch_proj.len(), 8 * pv_all);
        assert_eq!(weights.projector_fc2_bias.len(), 5);
        let vision = Qwen4Vision::new(config.clone()).unwrap();
        let prepared = vision.prepare_patches_rgb(&[0u8; 4 * 4 * 3], 4, 4).unwrap();
        let output = vision
            .encode_patches(&weights, &prepared.patches, 2, 2)
            .unwrap();
        assert_eq!(output.tokens.len(), 5);
        let _ = std::fs::remove_file(&main_path);
        let _ = std::fs::remove_file(&mmproj_path);
    }

    #[test]
    fn loader_rejects_unsupported_mmproj_variants() {
        let main_path = std::env::temp_dir().join(format!(
            "bitinf_qwen4_vision_bad_main_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mmproj_path = main_path.with_file_name(format!(
            "bitinf_qwen4_vision_bad_mmproj_{}.gguf",
            std::process::id()
        ));
        std::fs::write(&main_path, tiny_main_bytes()).unwrap();

        let bad_projector = GgufBuilder::new()
            .metadata_str("general.architecture", "clip")
            .metadata_bool("clip.has_vision_encoder", true)
            .metadata_str("clip.projector_type", "mlp")
            .metadata_bool("clip.use_gelu", true)
            .build();
        std::fs::write(&mmproj_path, bad_projector).unwrap();
        let model =
            Model::open(ModelConfig::new(&main_path).with_mmproj_path(&mmproj_path)).unwrap();
        assert!(matches!(
            Qwen4VisionConfig::from_model(model.projector().unwrap()),
            Err(VisionError::UnsupportedVariant {
                feature: "projector_type",
                ..
            })
        ));

        let deepstack = GgufBuilder::new()
            .metadata_str("general.architecture", "clip")
            .metadata_bool("clip.has_vision_encoder", true)
            .metadata_str("clip.projector_type", "qwen3vl_merger")
            .metadata_bool("clip.use_gelu", true)
            .metadata_bool_array("clip.vision.is_deepstack_layers", &[false, true])
            .build();
        std::fs::write(&mmproj_path, deepstack).unwrap();
        let model =
            Model::open(ModelConfig::new(&main_path).with_mmproj_path(&mmproj_path)).unwrap();
        assert!(matches!(
            Qwen4VisionConfig::from_model(model.projector().unwrap()),
            Err(VisionError::UnsupportedVariant {
                feature: "deepstack",
                ..
            })
        ));
        let _ = std::fs::remove_file(&main_path);
        let _ = std::fs::remove_file(&mmproj_path);
    }
}
