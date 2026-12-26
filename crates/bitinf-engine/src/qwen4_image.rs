//! Qwen4 image preprocessing: pure-Rust image decode, Qwen reader resize/center-pad,
//! patch-grid metadata and image placeholder expansion.
//!
//! References (baseline `4f07a6b18`):
//! * `ling32/ling32_vision.hpp` and
//!   `engine/src/ling32/ling32_vision.cpp` — `vision_smart_resize(reader_rule)`,
//!   Pillow-style fixed-point bicubic `vision_pil_resize_rgb`, Qwen reader
//!   `resize_pad_ceil` center padding, `vision_prepare_rgb` merge-block patchify,
//!   `vision_expand_pads` and Qwen M-RoPE grid rules.
//! * the Qwen4 vision conversion tool — Qwen4 image preprocessor
//!   values `(x/255 - 0.5)/0.5`, patch 16, merge 2, 8..1024 image token limits,
//!   and token ids 248056 `<|image_pad|>` / 248053 `<|vision_start|>` /
//!   248054 `<|vision_end|>`.
//! * `crate::qwen4_vision` — patchify contract: RGB8 normalized and emitted in merge
//!   block order `[C, T, P, P]` (temporal frames duplicated) for
//!   [`Qwen4Vision::prepare_patches_rgb`] / [`Qwen4Vision::encode_patches`].
//!
//! Decoding uses the pure-Rust `image` crate (`0.25.10`, no system codecs or C
//! bindings) with PNG, JPEG, WebP, GIF and BMP features. PNG support includes Adam7
//! interlacing, `tRNS` palette transparency, palette/grayscale/16-bit samples;
//! image-crate 16-bit narrowing to RGB8 is used. Alpha channels are dropped rather
//! than composited (matching the reference `stbi_load(..., 3)` RGB path), and animated
//! GIFs expose their first frame through `ImageReader::decode`. Resizing uses the
//! bit-exact fixed-point Pillow bicubic implementation and Qwen reader-rule center
//! padding. Output is a [`Qwen4PreparedImage`] carrying padded RGB8,
//! resized/padded dimensions, [`crate::qwen4_vision::PreparedVisionPatches`] ready for
//! `Qwen4Vision::encode_patches`, patch/merged grid sizes, image token count and the
//! image placeholder run. `expand_placeholders` expands the processor template.
//!
//! Unsupported/remaining work (typed errors): AVIF/HEIF, TIFF, PNM, QOI, TGA, ICO
//! and other formats outside the five enabled decoders; alpha compositing; resampling
//! kernels other than Pillow bicubic; color-managed or animated GIF timeline data.
//! JPEG output can differ slightly from libjpeg/stb_image due to IDCT implementation
//! details (validated against Pillow-backed fixtures with a small channel tolerance).
//! `Qwen4Engine` chains this preprocessor into vision encoding, placeholder expansion,
//! and high-level multimodal prefill/generation via `multimodal_prefill` /
//! `multimodal_generate`; image token ids are discovered from
//! `qwen4exp.ple.image_token_id` and `tokenizer.ggml.tokens` by
//! [`Qwen4ImageConfig::from_model`].

use std::fmt;
use std::io::Cursor;

use image::{ImageFormat, ImageReader};

use crate::model::Model;
use crate::qwen4_forward::Qwen4ModelMetadata;
use crate::qwen4_vision::{PreparedVisionPatches, Qwen4Vision, Qwen4VisionConfig, VisionError};

/// Preprocessing configuration derived from a [`Qwen4VisionConfig`] or supplied
/// explicitly for tests/other image budgets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4ImageConfig {
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// Bound on the decoded source image pixel count (before resize).
    pub max_source_pixels: usize,
    /// Token ids in the Qwen4 vocabulary.
    pub image_token: u32,
    pub vision_start_token: u32,
    pub vision_end_token: u32,
    /// `None` for Qwen4 (no newline after `vision_end`); callers can set a newline id
    /// for templates that need one.
    pub newline_token: Option<u32>,
}

impl Default for Qwen4ImageConfig {
    fn default() -> Self {
        let patch = 16usize;
        let merge = 2usize;
        let factor = patch * merge;
        let token_pixels = factor * factor;
        Self {
            patch_size: patch,
            spatial_merge_size: merge,
            min_pixels: 8 * token_pixels,
            max_pixels: 1024 * token_pixels,
            max_source_pixels: 16_000_000,
            image_token: 248_056,
            vision_start_token: 248_053,
            vision_end_token: 248_054,
            newline_token: None,
        }
    }
}

impl Qwen4ImageConfig {
    /// Derive Qwen4 preprocessing limits from the vision block config.
    pub fn from_vision(vision: &Qwen4VisionConfig) -> Result<Self, ImageError> {
        vision.validate().map_err(ImageError::Vision)?;
        let merge = vision.spatial_merge_size;
        let factor = vision
            .patch_size
            .checked_mul(merge)
            .ok_or(ImageError::SizeOverflow {
                what: "image_resize_factor",
            })?;
        let token_pixels = factor.checked_mul(factor).ok_or(ImageError::SizeOverflow {
            what: "image_token_pixels",
        })?;
        let merge_patches = merge.checked_mul(merge).ok_or(ImageError::SizeOverflow {
            what: "spatial_merge_patches",
        })?;
        let max_tokens = vision.max_patches / merge_patches;
        if max_tokens == 0 {
            return Err(ImageError::InvalidConfig {
                field: "max_patches",
                message: "vision max_patches is smaller than spatial_merge_size^2".to_string(),
            });
        }
        let min_tokens = 8usize.min(max_tokens);
        let min_pixels = min_tokens
            .checked_mul(token_pixels)
            .ok_or(ImageError::SizeOverflow { what: "min_pixels" })?;
        let max_pixels = max_tokens
            .checked_mul(token_pixels)
            .ok_or(ImageError::SizeOverflow { what: "max_pixels" })?;
        let config = Self {
            patch_size: vision.patch_size,
            spatial_merge_size: merge,
            min_pixels,
            max_pixels,
            max_source_pixels: 16_000_000,
            image_token: 248_056,
            vision_start_token: 248_053,
            vision_end_token: 248_054,
            newline_token: None,
        };
        config.validate()?;
        Ok(config)
    }

    /// Derive the image preprocessing config from a loaded multimodal model:
    /// dimensions/budgets come from `clip.vision.*`, while special token ids are
    /// discovered from `qwen4exp.ple.image_token_id` and the
    /// `tokenizer.ggml.tokens` string array (`<|image_pad|>`,
    /// `<|vision_start|>`, `<|vision_end|>`). When tokenizer metadata is absent,
    /// the Qwen4 defaults (248056/248053/248054) are used and must fit the
    /// model vocabulary.
    pub fn from_model(model: &Model, vision: &Qwen4VisionConfig) -> Result<Self, ImageError> {
        Self::from_source(model, vision)
    }

    pub(crate) fn from_source(
        model: &dyn Qwen4ModelMetadata,
        vision: &Qwen4VisionConfig,
    ) -> Result<Self, ImageError> {
        let mut config = Self::from_vision(vision)?;
        let metadata = model.metadata();
        if let Some(value) = metadata.get("qwen4exp.ple.image_token_id") {
            let id = value
                .as_u64()
                .or_else(|| value.as_i64().and_then(|v| u64::try_from(v).ok()))
                .ok_or_else(|| ImageError::InvalidConfig {
                    field: "qwen4exp.ple.image_token_id",
                    message: "must be a non-negative integer".to_string(),
                })?;
            config.image_token = u32::try_from(id).map_err(|_| ImageError::InvalidConfig {
                field: "image_token_id",
                message: format!("image token id {id} does not fit u32"),
            })?;
        }
        if let Some(value) = metadata.get("tokenizer.ggml.tokens") {
            let array = value.as_array().ok_or_else(|| ImageError::InvalidConfig {
                field: "tokenizer.ggml.tokens",
                message: "must be a string array".to_string(),
            })?;
            let tokens = array
                .as_strings()
                .ok_or_else(|| ImageError::InvalidConfig {
                    field: "tokenizer.ggml.tokens",
                    message: "must be a string array".to_string(),
                })?;
            for (index, token) in tokens.iter().enumerate() {
                let id = u32::try_from(index).map_err(|_| ImageError::SizeOverflow {
                    what: "image_token_id",
                })?;
                match token.as_str() {
                    "<|image_pad|>" => config.image_token = id,
                    "<|vision_start|>" => config.vision_start_token = id,
                    "<|vision_end|>" => config.vision_end_token = id,
                    _ => {}
                }
            }
        }
        if let Some(vocab) = model.architecture().vocab_size {
            let vocab_usize = usize::try_from(vocab).unwrap_or(usize::MAX);
            for (field, id) in [
                ("image_token_id", config.image_token),
                ("vision_start_token_id", config.vision_start_token),
                ("vision_end_token_id", config.vision_end_token),
            ] {
                if (id as usize) >= vocab_usize {
                    return Err(ImageError::InvalidConfig {
                        field,
                        message: format!(
                            "token id {id} is outside model vocabulary size {vocab_usize}; configure tokenizer.ggml.tokens and/or qwen4exp.ple.image_token_id"
                        ),
                    });
                }
            }
        }
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), ImageError> {
        for (field, value) in [
            ("patch_size", self.patch_size),
            ("spatial_merge_size", self.spatial_merge_size),
            ("max_pixels", self.max_pixels),
            ("max_source_pixels", self.max_source_pixels),
        ] {
            if value == 0 {
                return Err(ImageError::InvalidConfig {
                    field,
                    message: "must be positive".to_string(),
                });
            }
        }
        if self.min_pixels > self.max_pixels {
            return Err(ImageError::InvalidConfig {
                field: "min_pixels",
                message: format!(
                    "min_pixels {} exceeds max_pixels {}",
                    self.min_pixels, self.max_pixels
                ),
            });
        }
        self.patch_size
            .checked_mul(self.spatial_merge_size)
            .ok_or(ImageError::SizeOverflow {
                what: "image_resize_factor",
            })?;
        Ok(())
    }

    /// Build the placeholder run for an image with `image_tokens` merged tokens.
    pub fn placeholder_run(&self, image_tokens: usize) -> ImagePlaceholderRun {
        ImagePlaceholderRun {
            start_token: self.vision_start_token,
            image_token: self.image_token,
            end_token: self.vision_end_token,
            image_tokens,
        }
    }

    /// Expand `ids` where each picture is one `<|image_pad|>` wrapped by
    /// `<|vision_start|> ... <|vision_end|>` into runs of `image_token_counts[k]`
    /// image-pad tokens. Qwen4's processor appends no newline after `vision_end` unless
    /// `newline_token` is explicitly set.
    pub fn expand_placeholders(
        &self,
        ids: &[u32],
        image_token_counts: &[usize],
    ) -> Result<PlaceholderExpansion, ImageError> {
        let placeholder_count = ids
            .iter()
            .filter(|&&token| token == self.image_token)
            .count();
        if placeholder_count != image_token_counts.len() {
            return Err(ImageError::InvalidInput {
                what: "placeholder_count",
                message: format!(
                    "{} image placeholders for {} image token counts",
                    placeholder_count,
                    image_token_counts.len()
                ),
            });
        }
        let mut expanded = Vec::new();
        let mut total_image_tokens = 0usize;
        let mut image_index = 0usize;
        let mut position = 0usize;
        while position < ids.len() {
            let token = ids[position];
            if token != self.image_token {
                expanded.push(token);
                position += 1;
                continue;
            }
            let count = image_token_counts[image_index];
            if count == 0 {
                return Err(ImageError::InvalidInput {
                    what: "image_tokens",
                    message: "an image placeholder cannot expand to zero tokens".to_string(),
                });
            }
            let wrapped = !expanded.is_empty()
                && expanded.last() == Some(&self.vision_start_token)
                && position + 1 < ids.len()
                && ids[position + 1] == self.vision_end_token;
            if !wrapped {
                return Err(ImageError::InvalidInput {
                    what: "image_placeholder",
                    message: "image placeholder is not wrapped by vision_start/vision_end"
                        .to_string(),
                });
            }
            expanded.extend(std::iter::repeat_n(self.image_token, count));
            expanded.push(self.vision_end_token);
            if let Some(newline) = self.newline_token {
                expanded.push(newline);
            }
            total_image_tokens =
                total_image_tokens
                    .checked_add(count)
                    .ok_or(ImageError::SizeOverflow {
                        what: "expanded_image_tokens",
                    })?;
            image_index += 1;
            position += 2;
        }
        Ok(PlaceholderExpansion {
            ids: expanded,
            image_tokens: image_token_counts.to_vec(),
            total_image_tokens,
            placeholders_expanded: image_token_counts.len(),
        })
    }
}

/// Typed image preprocessing errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageError {
    InvalidConfig {
        field: &'static str,
        message: String,
    },
    UnsupportedVariant {
        feature: &'static str,
        detail: String,
    },
    Decode {
        format: &'static str,
        message: String,
    },
    ShapeMismatch {
        what: String,
        expected: usize,
        actual: usize,
    },
    SizeOverflow {
        what: &'static str,
    },
    InvalidInput {
        what: &'static str,
        message: String,
    },
    TooManyPixels {
        pixels: usize,
        max_pixels: usize,
    },
    AllocationFailed {
        what: &'static str,
        elements: usize,
    },
    Vision(VisionError),
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, message } => {
                write!(f, "invalid image config {field}: {message}")
            }
            Self::UnsupportedVariant { feature, detail } => {
                write!(f, "unsupported image variant ({feature}): {detail}")
            }
            Self::Decode { format, message } => write!(f, "cannot decode {format}: {message}"),
            Self::ShapeMismatch {
                what,
                expected,
                actual,
            } => write!(
                f,
                "image shape mismatch for {what}: expected {expected}, got {actual}"
            ),
            Self::SizeOverflow { what } => {
                write!(f, "image size overflow while computing {what}")
            }
            Self::InvalidInput { what, message } => write!(f, "invalid image {what}: {message}"),
            Self::TooManyPixels { pixels, max_pixels } => write!(
                f,
                "image has {pixels} pixels, exceeding bounded maximum {max_pixels}"
            ),
            Self::AllocationFailed { what, elements } => {
                write!(f, "failed to allocate {elements} bytes for image {what}")
            }
            Self::Vision(error) => write!(f, "vision patchify failed: {error}"),
        }
    }
}

impl std::error::Error for ImageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vision(error) => Some(error),
            _ => None,
        }
    }
}

impl From<VisionError> for ImageError {
    fn from(error: VisionError) -> Self {
        Self::Vision(error)
    }
}

/// Decoded RGB8 image (alpha is dropped, as in the reference `stbi_load(...,3)` path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Image placeholder run metadata emitted with a prepared image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImagePlaceholderRun {
    pub start_token: u32,
    pub image_token: u32,
    pub end_token: u32,
    pub image_tokens: usize,
}

impl ImagePlaceholderRun {
    /// Tokens that replace `<|vision_start|> <|image_pad|> <|vision_end|>` for this
    /// picture (no trailing newline).
    pub fn tokens(&self) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(self.image_tokens + 2);
        tokens.push(self.start_token);
        tokens.extend(std::iter::repeat_n(self.image_token, self.image_tokens));
        tokens.push(self.end_token);
        tokens
    }

    pub fn total_tokens(&self) -> usize {
        self.image_tokens + 2
    }
}

/// Output of placeholder expansion for a prompt template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceholderExpansion {
    pub ids: Vec<u32>,
    pub image_tokens: Vec<usize>,
    pub total_image_tokens: usize,
    pub placeholders_expanded: usize,
}

/// Resized/center-padded image plus the exact patchify input for `Qwen4Vision`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4PreparedImage {
    /// Ready for `Qwen4Vision::encode_patches`.
    pub patches: PreparedVisionPatches,
    /// Center-padded RGB8 (`padded_width * padded_height * 3`).
    pub padded_rgb: Vec<u8>,
    pub padded_width: usize,
    pub padded_height: usize,
    /// Resized picture content dimensions before center padding.
    pub content_width: usize,
    pub content_height: usize,
    pub padding_left: usize,
    pub padding_top: usize,
    pub patch_rows: usize,
    pub patch_cols: usize,
    pub merged_rows: usize,
    pub merged_cols: usize,
    pub image_tokens: usize,
    pub placeholder_run: ImagePlaceholderRun,
}

/// Qwen4 image preprocessing facade.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4ImagePreprocessor {
    config: Qwen4ImageConfig,
}

impl Qwen4ImagePreprocessor {
    pub fn new(config: Qwen4ImageConfig) -> Result<Self, ImageError> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn from_vision(vision: &Qwen4Vision) -> Result<Self, ImageError> {
        Self::new(Qwen4ImageConfig::from_vision(vision.config())?)
    }

    pub fn config(&self) -> &Qwen4ImageConfig {
        &self.config
    }

    /// Decode a PNG with the configured source-pixel bound.
    pub fn decode_png(&self, png: &[u8]) -> Result<DecodedImage, ImageError> {
        decode_png(png, self.config.max_source_pixels)
    }

    /// Decode PNG/JPEG/WebP/GIF/BMP bytes with the configured source-pixel bound.
    pub fn decode_image(&self, bytes: &[u8]) -> Result<DecodedImage, ImageError> {
        decode_image(bytes, self.config.max_source_pixels)
    }

    /// Decode a PNG and run Qwen reader resize, center pad, and vision patchify.
    pub fn preprocess_png(
        &self,
        vision: &Qwen4Vision,
        png: &[u8],
    ) -> Result<Qwen4PreparedImage, ImageError> {
        let decoded = self.decode_png(png)?;
        self.preprocess_rgb(vision, &decoded.rgb, decoded.width, decoded.height)
    }

    /// Decode PNG/JPEG/WebP/GIF/BMP and run Qwen reader resize, center pad, patchify.
    pub fn preprocess_image(
        &self,
        vision: &Qwen4Vision,
        bytes: &[u8],
    ) -> Result<Qwen4PreparedImage, ImageError> {
        let decoded = self.decode_image(bytes)?;
        self.preprocess_rgb(vision, &decoded.rgb, decoded.width, decoded.height)
    }

    /// Resize/center-pad an RGB8 image and return the exact `Qwen4Vision::encode_patches`
    /// input plus grid/placeholder metadata.
    pub fn preprocess_rgb(
        &self,
        vision: &Qwen4Vision,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Qwen4PreparedImage, ImageError> {
        let vision_config = vision.config();
        if vision_config.patch_size != self.config.patch_size
            || vision_config.spatial_merge_size != self.config.spatial_merge_size
        {
            return Err(ImageError::InvalidConfig {
                field: "vision_config",
                message: format!(
                    "preprocessor patch/merge ({},{}) does not match vision ({},{})",
                    self.config.patch_size,
                    self.config.spatial_merge_size,
                    vision_config.patch_size,
                    vision_config.spatial_merge_size
                ),
            });
        }
        if width == 0 || height == 0 {
            return Err(ImageError::InvalidInput {
                what: "dimensions",
                message: "width and height must be positive".to_string(),
            });
        }
        let source_pixels = checked_mul("source_pixels", width, height)?;
        if source_pixels > self.config.max_source_pixels {
            return Err(ImageError::TooManyPixels {
                pixels: source_pixels,
                max_pixels: self.config.max_source_pixels,
            });
        }
        let rgb_len = checked_mul("rgb_bytes", source_pixels, 3)?;
        check_len("rgb", rgb.len(), rgb_len)?;
        let factor = checked_mul(
            "resize_factor",
            self.config.patch_size,
            self.config.spatial_merge_size,
        )?;
        let (target_height, target_width) = qwen4_smart_resize(
            height,
            width,
            factor,
            self.config.min_pixels,
            self.config.max_pixels,
        )?;
        let resized = resize_and_center_pad_qwen(rgb, width, height, target_width, target_height)?;
        let patches = vision
            .prepare_patches_rgb(&resized.rgb, resized.padded_width, resized.padded_height)
            .map_err(ImageError::Vision)?;
        let merge = self.config.spatial_merge_size;
        let patch_rows = patches.patch_rows;
        let patch_cols = patches.patch_cols;
        let merged_rows = patch_rows / merge;
        let merged_cols = patch_cols / merge;
        let image_tokens = checked_mul("image_tokens", merged_rows, merged_cols)?;
        let placeholder_run = self.config.placeholder_run(image_tokens);
        Ok(Qwen4PreparedImage {
            patches,
            padded_rgb: resized.rgb,
            padded_width: resized.padded_width,
            padded_height: resized.padded_height,
            content_width: resized.content_width,
            content_height: resized.content_height,
            padding_left: resized.padding_left,
            padding_top: resized.padding_top,
            patch_rows,
            patch_cols,
            merged_rows,
            merged_cols,
            image_tokens,
            placeholder_run,
        })
    }

    /// Expand a prompt template with one `<|image_pad|>` per picture.
    pub fn expand_placeholders(
        &self,
        ids: &[u32],
        image_token_counts: &[usize],
    ) -> Result<PlaceholderExpansion, ImageError> {
        self.config.expand_placeholders(ids, image_token_counts)
    }

    /// Convenience expansion for a prompt carrying one picture.
    pub fn expand_prompt_for_image(
        &self,
        ids: &[u32],
        image_tokens: usize,
    ) -> Result<PlaceholderExpansion, ImageError> {
        self.config.expand_placeholders(ids, &[image_tokens])
    }
}

/// Compute Qwen's reader-rule smart resize target `(height, width)` in pixels.
///
/// Uses the float32 expressions of the reference `vision_smart_resize(reader_rule=true)`:
/// `round(input / factor)` with half away from zero, then area clamping to
/// `[min_pixels, max_pixels]` while keeping dimensions multiples of `factor`.
pub fn qwen4_smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), ImageError> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(ImageError::InvalidConfig {
            field: "image_dimensions",
            message: "height, width and factor must be positive".to_string(),
        });
    }
    let maximum = height.max(width) as f64;
    let minimum = height.min(width) as f64;
    if maximum / minimum > 200.0 {
        return Err(ImageError::InvalidInput {
            what: "aspect_ratio",
            message: format!("aspect ratio {:.3} exceeds 200", maximum / minimum),
        });
    }
    let wf = width as f32;
    let hf = height as f32;
    let af = factor as f32;
    let mut w_bar = checked_mul(
        "resize_width",
        factor,
        ((wf / af).round() as i64).max(1) as usize,
    )?;
    let mut h_bar = checked_mul(
        "resize_height",
        factor,
        ((hf / af).round() as i64).max(1) as usize,
    )?;
    let area = (h_bar as i64).saturating_mul(w_bar as i64);
    if max_pixels > 0 && area > max_pixels as i64 {
        let beta = ((hf * wf) / max_pixels as f32).sqrt();
        let h_units = ((hf / beta / af).floor() as i64).max(1) as usize;
        let w_units = ((wf / beta / af).floor() as i64).max(1) as usize;
        h_bar = checked_mul("resize_height", factor, h_units)?;
        w_bar = checked_mul("resize_width", factor, w_units)?;
    } else if min_pixels > 0 && area < min_pixels as i64 {
        let beta = (min_pixels as f32 / (hf * wf)).sqrt();
        let h_units = ((hf * beta / af).ceil() as i64).max(1) as usize;
        let w_units = ((wf * beta / af).ceil() as i64).max(1) as usize;
        h_bar = checked_mul("resize_height", factor, h_units)?;
        w_bar = checked_mul("resize_width", factor, w_units)?;
    }
    Ok((h_bar, w_bar))
}

struct ResizeTaps {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn make_taps(in_size: usize, out_size: usize) -> Result<ResizeTaps, ImageError> {
    if in_size == 0 || out_size == 0 {
        return Err(ImageError::InvalidInput {
            what: "resize",
            message: "input/output size must be positive".to_string(),
        });
    }
    let scale = in_size as f64 / out_size as f64;
    let fs = scale.max(1.0);
    let support = 2.0 * fs;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut bounds = vec![(0usize, 0usize); out_size];
    let weights_len = checked_mul("resize_taps", out_size, ksize)?;
    let mut weights = vec![0i32; weights_len];
    let mut k = vec![0.0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / fs;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64).max(0) as usize;
        let count = xmax.saturating_sub(xmin);
        let mut sum = 0.0;
        k.fill(0.0);
        for (index, slot) in k.iter_mut().enumerate().take(count) {
            let weight = bicubic(((index + xmin) as f64 - center + 0.5) * ss);
            *slot = weight;
            sum += weight;
        }
        if sum != 0.0 {
            for weight in k.iter_mut().take(count) {
                *weight /= sum;
            }
        }
        for x in 0..ksize {
            let value = k[x];
            weights[xx * ksize + x] = if value < 0.0 {
                (-0.5 + value * (1i32 << 22) as f64) as i32
            } else {
                (0.5 + value * (1i32 << 22) as f64) as i32
            };
        }
        bounds[xx] = (xmin, count);
    }
    Ok(ResizeTaps {
        ksize,
        bounds,
        weights,
    })
}

fn clip8(value: i64) -> u8 {
    let shifted = value >> 22;
    if shifted < 0 {
        0
    } else if shifted > 255 {
        255
    } else {
        shifted as u8
    }
}

/// Reference/Pillow bicubic resize (22-bit fixed-point taps, horizontal pass then
/// vertical, 8-bit intermediate, skipped when that axis is unchanged).
fn resize_pil_rgb(
    source: &[u8],
    source_width: usize,
    source_height: usize,
    target_width: usize,
    target_height: usize,
) -> Result<Vec<u8>, ImageError> {
    if source_width == 0 || source_height == 0 || target_width == 0 || target_height == 0 {
        return Err(ImageError::InvalidInput {
            what: "resize",
            message: "dimensions must be positive".to_string(),
        });
    }
    check_len(
        "resize_source",
        source.len(),
        checked_mul(
            "resize_source",
            checked_mul("resize_source_pixels", source_width, source_height)?,
            3,
        )?,
    )?;
    let mut current = source.to_vec();
    let mut current_width = source_width;
    if target_width != source_width {
        let taps = make_taps(source_width, target_width)?;
        let mut mid = vec![
            0u8;
            checked_mul(
                "resize_mid",
                checked_mul("resize_mid_pixels", target_width, source_height)?,
                3
            )?
        ];
        for y in 0..source_height {
            for x in 0..target_width {
                let (xmin, count) = taps.bounds[x];
                let k = &taps.weights[x * taps.ksize..x * taps.ksize + taps.ksize];
                for channel in 0..3 {
                    let mut sum = 1i64 << 21;
                    for index in 0..count {
                        sum += source[(y * source_width + xmin + index) * 3 + channel] as i64
                            * k[index] as i64;
                    }
                    mid[(y * target_width + x) * 3 + channel] = clip8(sum);
                }
            }
        }
        current = mid;
        current_width = target_width;
    }
    if target_height != source_height {
        let taps = make_taps(source_height, target_height)?;
        let mut destination = vec![
            0u8;
            checked_mul(
                "resize_output",
                checked_mul("resize_output_pixels", current_width, target_height)?,
                3,
            )?
        ];
        for y in 0..target_height {
            let (ymin, count) = taps.bounds[y];
            let k = &taps.weights[y * taps.ksize..y * taps.ksize + taps.ksize];
            for x in 0..current_width {
                for channel in 0..3 {
                    let mut sum = 1i64 << 21;
                    for index in 0..count {
                        sum += current[((ymin + index) * current_width + x) * 3 + channel] as i64
                            * k[index] as i64;
                    }
                    destination[(y * current_width + x) * 3 + channel] = clip8(sum);
                }
            }
        }
        current = destination;
    }
    Ok(current)
}

struct ResizePadResult {
    rgb: Vec<u8>,
    padded_width: usize,
    padded_height: usize,
    content_width: usize,
    content_height: usize,
    padding_left: usize,
    padding_top: usize,
}

fn resize_and_center_pad_qwen(
    rgb: &[u8],
    source_width: usize,
    source_height: usize,
    target_width: usize,
    target_height: usize,
) -> Result<ResizePadResult, ImageError> {
    let ratio = (target_width as f64 / source_width as f64)
        .min(target_height as f64 / source_height as f64);
    let content_width = ((source_width as f64 * ratio).ceil() as usize).min(target_width);
    let content_height = ((source_height as f64 * ratio).ceil() as usize).min(target_height);
    if content_width == 0 || content_height == 0 {
        return Err(ImageError::InvalidInput {
            what: "resize",
            message: "center-pad content became empty".to_string(),
        });
    }
    let fitted = resize_pil_rgb(
        rgb,
        source_width,
        source_height,
        content_width,
        content_height,
    )?;
    let (padded, padding_left, padding_top) =
        if content_width == target_width && content_height == target_height {
            (fitted, 0, 0)
        } else {
            let padded_len = checked_mul(
                "padded_rgb",
                checked_mul("padded_pixels", target_width, target_height)?,
                3,
            )?;
            let mut padded = vec![0u8; padded_len];
            let left = (target_width - content_width) / 2;
            let top = (target_height - content_height) / 2;
            for y in 0..content_height {
                let source_start = y * content_width * 3;
                let destination_start = ((y + top) * target_width + left) * 3;
                padded[destination_start..destination_start + content_width * 3]
                    .copy_from_slice(&fitted[source_start..source_start + content_width * 3]);
            }
            (padded, left, top)
        };
    Ok(ResizePadResult {
        rgb: padded,
        padded_width: target_width,
        padded_height: target_height,
        content_width,
        content_height,
        padding_left,
        padding_top,
    })
}

/// Decode an image byte stream into RGB8 with a bounded source pixel count.
///
/// The pure-Rust `image` crate features enabled for this crate cover PNG (including
/// Adam7 interlacing, tRNS expansion, palette/grayscale and 16-bit samples), JPEG,
/// WebP, GIF and BMP. Alpha is dropped rather than composited, matching the reference
/// `stbi_load(..., 3)` RGB path; 16-bit sample narrowing follows the decoder's
/// conversion to 8-bit RGB. Other detected formats are rejected with a typed error.
pub fn decode_image(data: &[u8], max_pixels: usize) -> Result<DecodedImage, ImageError> {
    let format = image::guess_format(data).map_err(|error| ImageError::Decode {
        format: "image",
        message: error.to_string(),
    })?;
    let name = match format {
        ImageFormat::Png => "png",
        ImageFormat::Jpeg => "jpeg",
        ImageFormat::WebP => "webp",
        ImageFormat::Gif => "gif",
        ImageFormat::Bmp => "bmp",
        other => {
            return Err(ImageError::UnsupportedVariant {
                feature: "image_format",
                detail: format!(
                    "detected format {other:?} is not supported; supported: png, jpeg, webp, gif, bmp"
                ),
            });
        }
    };
    decode_with_format(data, format, name, max_pixels)
}

fn decode_with_format(
    data: &[u8],
    format: ImageFormat,
    name: &'static str,
    max_pixels: usize,
) -> Result<DecodedImage, ImageError> {
    let reader = ImageReader::with_format(Cursor::new(data), format);
    let (width_u32, height_u32) = reader
        .into_dimensions()
        .map_err(|error| ImageError::Decode {
            format: name,
            message: error.to_string(),
        })?;
    let width = usize::try_from(width_u32).map_err(|_| ImageError::SizeOverflow {
        what: "decoded_width",
    })?;
    let height = usize::try_from(height_u32).map_err(|_| ImageError::SizeOverflow {
        what: "decoded_height",
    })?;
    let pixels = checked_mul("image_pixels", width, height)?;
    if pixels > max_pixels {
        return Err(ImageError::TooManyPixels { pixels, max_pixels });
    }
    let dynamic = ImageReader::with_format(Cursor::new(data), format)
        .decode()
        .map_err(|error| ImageError::Decode {
            format: name,
            message: error.to_string(),
        })?;
    let rgb = dynamic.to_rgb8();
    if rgb.width() as usize != width || rgb.height() as usize != height {
        return Err(ImageError::Decode {
            format: name,
            message: "decoded dimensions changed after header validation".to_string(),
        });
    }
    let rgb_len = checked_mul("decoded_rgb", pixels, 3)?;
    if rgb.as_raw().len() != rgb_len {
        return Err(ImageError::ShapeMismatch {
            what: "decoded_rgb".to_string(),
            expected: rgb_len,
            actual: rgb.as_raw().len(),
        });
    }
    Ok(DecodedImage {
        width,
        height,
        rgb: rgb.into_raw(),
    })
}

/// Decode a PNG (all image-crate PNG features: interlace, tRNS, 1..16-bit) into RGB8.
pub fn decode_png(png: &[u8], max_pixels: usize) -> Result<DecodedImage, ImageError> {
    match image::guess_format(png) {
        Ok(ImageFormat::Png) => decode_with_format(png, ImageFormat::Png, "png", max_pixels),
        Ok(other) => Err(ImageError::Decode {
            format: "png",
            message: format!("input is not PNG (detected {other:?})"),
        }),
        Err(error) => Err(ImageError::Decode {
            format: "png",
            message: error.to_string(),
        }),
    }
}

fn checked_mul(what: &'static str, left: usize, right: usize) -> Result<usize, ImageError> {
    left.checked_mul(right)
        .ok_or(ImageError::SizeOverflow { what })
}

fn check_len(what: &str, actual: usize, expected: usize) -> Result<(), ImageError> {
    if actual != expected {
        return Err(ImageError::ShapeMismatch {
            what: what.to_string(),
            expected,
            actual,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
                crc = (crc >> 1) ^ mask;
            }
        }
        !crc
    }

    fn adler32(data: &[u8]) -> u32 {
        let mut a = 1u32;
        let mut b = 0u32;
        for &byte in data {
            a = (a + u32::from(byte)) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn tiny_vision_config() -> Qwen4VisionConfig {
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
            max_patches: 64,
        }
    }

    fn tiny_image_config() -> Qwen4ImageConfig {
        Qwen4ImageConfig {
            patch_size: 2,
            spatial_merge_size: 2,
            min_pixels: 16,
            max_pixels: 256,
            max_source_pixels: 10_000,
            image_token: 100,
            vision_start_token: 101,
            vision_end_token: 102,
            newline_token: None,
        }
    }

    fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut chunk = Vec::with_capacity(data.len() + 12);
        chunk.extend_from_slice(&(data.len() as u32).to_be_bytes());
        chunk.extend_from_slice(kind);
        chunk.extend_from_slice(data);
        let mut crc_input = Vec::with_capacity(4 + data.len());
        crc_input.extend_from_slice(kind);
        crc_input.extend_from_slice(data);
        chunk.extend_from_slice(&crc32(&crc_input).to_be_bytes());
        chunk
    }

    fn zlib_stored(data: &[u8]) -> Vec<u8> {
        let mut stream = vec![0x78, 0x01];
        let mut offset = 0usize;
        while offset < data.len() {
            let count = (data.len() - offset).min(65_535);
            let final_block = offset + count == data.len();
            stream.push(u8::from(final_block));
            let length = count as u16;
            stream.extend_from_slice(&length.to_le_bytes());
            stream.extend_from_slice(&(!length).to_le_bytes());
            stream.extend_from_slice(&data[offset..offset + count]);
            offset += count;
        }
        stream.extend_from_slice(&adler32(data).to_be_bytes());
        stream
    }

    fn make_png(
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        palette: Option<&[u8]>,
        scanlines: &[u8],
        interlace: u8,
    ) -> Vec<u8> {
        let mut png = PNG_SIGNATURE.to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(bit_depth);
        ihdr.push(color_type);
        ihdr.push(0);
        ihdr.push(0);
        ihdr.push(interlace);
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        if let Some(palette) = palette {
            png.extend_from_slice(&png_chunk(b"PLTE", palette));
        }
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib_stored(scanlines)));
        png.extend_from_slice(&png_chunk(b"IEND", &[]));
        png
    }

    fn make_rgb_png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
        assert_eq!(rgb.len(), width * height * 3);
        let mut scanlines = Vec::with_capacity(height * (1 + width * 3));
        for y in 0..height {
            scanlines.push(0);
            scanlines.extend_from_slice(&rgb[y * width * 3..(y + 1) * width * 3]);
        }
        make_png(width as u32, height as u32, 8, 2, None, &scanlines, 0)
    }

    #[test]
    fn png_decoder_handles_rgb_rgba_gray_palette_and_compressed_blocks() {
        let rgb = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let png = make_rgb_png(2, 2, &rgb);
        let decoded = decode_png(&png, 100).unwrap();
        assert_eq!((decoded.width, decoded.height), (2, 2));
        assert_eq!(decoded.rgb, rgb);

        let rgba_scanlines = vec![
            0, 10, 20, 30, 255, //
            0, 40, 50, 60, 0,
        ];
        let rgba_png = make_png(1, 2, 8, 6, None, &rgba_scanlines, 0);
        let decoded = decode_png(&rgba_png, 100).unwrap();
        assert_eq!(decoded.rgb, vec![10, 20, 30, 40, 50, 60]);

        let gray4_scanlines = vec![0, 0x0f, 0x80];
        let gray_png = make_png(3, 1, 4, 0, None, &gray4_scanlines, 0);
        let decoded = decode_png(&gray_png, 100).unwrap();
        assert_eq!(decoded.rgb, vec![0, 0, 0, 255, 255, 255, 136, 136, 136]);

        let palette = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let palette_scanlines = vec![0, 0x1b];
        let palette_png = make_png(4, 1, 2, 3, Some(&palette), &palette_scanlines, 0);
        let decoded = decode_png(&palette_png, 100).unwrap();
        assert_eq!(
            decoded.rgb,
            vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]
        );

        const COMPRESSED_RGB_PNG: &[u8] = &[
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 4, 0, 0, 0, 4,
            8, 2, 0, 0, 0, 38, 147, 9, 41, 0, 0, 0, 46, 73, 68, 65, 84, 120, 218, 99, 96, 224, 18,
            209, 48, 178, 9, 136, 74, 169, 104, 234, 97, 16, 145, 211, 176, 113, 11, 72, 201, 171,
            232, 153, 182, 128, 1, 46, 188, 96, 213, 22, 6, 184, 240, 150, 125, 39, 0, 141, 115,
            18, 193, 208, 224, 83, 126, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
        ];
        let decoded = decode_png(COMPRESSED_RGB_PNG, 100).unwrap();
        assert_eq!((decoded.width, decoded.height), (4, 4));
        let expected_compressed = [
            0, 10, 20, 40, 50, 60, 80, 90, 100, 120, 130, 140, 20, 30, 40, 60, 70, 80, 100, 110,
            120, 140, 150, 160, 40, 50, 60, 80, 90, 100, 120, 130, 140, 160, 170, 180, 60, 70, 80,
            100, 110, 120, 140, 150, 160, 180, 190, 200,
        ];
        assert_eq!(decoded.rgb, expected_compressed);

        const DYNAMIC_RGB_PNG: &[u8] = &[
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 64, 0, 0, 0, 64,
            8, 2, 0, 0, 0, 37, 11, 230, 137, 0, 0, 0, 254, 73, 68, 65, 84, 120, 218, 237, 207, 217,
            86, 129, 1, 24, 133, 225, 63, 133, 84, 50, 150, 66, 104, 160, 12, 37, 115, 69, 105, 22,
            138, 16, 169, 251, 191, 16, 103, 251, 6, 246, 209, 183, 214, 94, 235, 189, 128, 247,
            113, 156, 84, 7, 173, 165, 239, 145, 43, 243, 128, 214, 143, 187, 104, 227, 228, 17,
            185, 79, 159, 144, 231, 236, 25, 121, 179, 47, 104, 51, 247, 138, 124, 231, 111, 104,
            235, 226, 29, 109, 231, 123, 104, 167, 240, 129, 252, 197, 62, 218, 45, 13, 80, 224,
            114, 136, 28, 1, 4, 32, 1, 22, 167, 131, 87, 159, 72, 0, 1, 88, 128, 197, 233, 80, 249,
            11, 9, 32, 0, 11, 176, 56, 29, 190, 30, 33, 1, 4, 96, 1, 22, 167, 35, 149, 49, 18, 64,
            0, 22, 96, 113, 58, 90, 253, 70, 2, 8, 192, 2, 44, 78, 239, 213, 38, 72, 0, 1, 88, 128,
            197, 233, 253, 250, 20, 9, 32, 0, 11, 176, 56, 29, 107, 204, 144, 0, 2, 176, 0, 139,
            211, 7, 205, 31, 36, 128, 0, 44, 192, 226, 244, 97, 107, 142, 4, 16, 128, 5, 88, 156,
            142, 223, 44, 144, 0, 2, 176, 0, 139, 211, 137, 219, 95, 36, 128, 0, 44, 192, 226, 116,
            242, 110, 137, 4, 16, 128, 5, 88, 156, 62, 106, 255, 33, 1, 4, 96, 1, 22, 167, 83, 157,
            127, 36, 128, 0, 36, 96, 5, 230, 239, 112, 121, 89, 3, 159, 58, 0, 0, 0, 0, 73, 69, 78,
            68, 174, 66, 96, 130,
        ];
        let decoded = decode_png(DYNAMIC_RGB_PNG, 100_000).unwrap();
        assert_eq!((decoded.width, decoded.height), (64, 64));
        for y in 0..64 {
            for x in 0..64 {
                for channel in 0..3 {
                    let expected = ((x / 4 + y / 4 + channel * 30) % 256) as u8;
                    assert_eq!(decoded.rgb[(y * 64 + x) * 3 + channel], expected);
                }
            }
        }

        // Filter coverage: row 0 uses Sub, row 1 uses Up, and a second image uses Paeth.
        let filtered = vec![
            1, 10, 20, 30, 30, 30, 30, // row0 raw 10,20,30,40,50,60
            2, 60, 60, 60, 60, 60, 60, // row1 raw 70,80,90,100,110,120
        ];
        let filtered_png = make_png(2, 2, 8, 2, None, &filtered, 0);
        let decoded = decode_png(&filtered_png, 100).unwrap();
        assert_eq!(
            decoded.rgb,
            vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
        );
        let paeth = vec![
            0, 10, 20, 30, 40, 50, 60, // row0
            4, 60, 60, 60, 30, 30, 30, // row1 Paeth residual (RGB bpp = 3)
        ];
        let paeth_png = make_png(2, 2, 8, 2, None, &paeth, 0);
        let decoded = decode_png(&paeth_png, 100).unwrap();
        assert_eq!(
            decoded.rgb,
            vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
        );

        let bad_signature = b"not a png";
        assert!(matches!(
            decode_png(bad_signature, 100),
            Err(ImageError::Decode { .. })
        ));
        let mut corrupt = png.clone();
        corrupt[40] ^= 0xff;
        assert!(matches!(
            decode_png(&corrupt, 100),
            Err(ImageError::Decode { .. })
        ));
        let interlaced = make_png(
            2,
            2,
            8,
            2,
            None,
            &[0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12],
            1,
        );
        assert!(matches!(
            decode_png(&interlaced, 100),
            Err(ImageError::Decode { .. })
        ));
        assert!(matches!(
            decode_png(&png, 3),
            Err(ImageError::TooManyPixels { .. })
        ));
    }

    #[test]
    fn smart_resize_matches_qwen_reader_rule() {
        assert_eq!(qwen4_smart_resize(5, 10, 4, 16, 256).unwrap(), (4, 12));
        assert_eq!(qwen4_smart_resize(10, 5, 4, 16, 256).unwrap(), (12, 4));
        assert_eq!(qwen4_smart_resize(2, 6, 4, 16, 256).unwrap(), (4, 8));
        assert_eq!(qwen4_smart_resize(1, 1, 4, 64, 1024).unwrap(), (8, 8));
        assert_eq!(qwen4_smart_resize(100, 100, 4, 16, 256).unwrap(), (16, 16));
        assert!(matches!(
            qwen4_smart_resize(1, 201, 4, 16, 256),
            Err(ImageError::InvalidInput {
                what: "aspect_ratio",
                ..
            })
        ));
    }

    #[test]
    fn pil_bicubic_resize_matches_hardcoded_reference() {
        let source = [0u8, 0, 0, 255, 255, 255];
        assert_eq!(
            resize_pil_rgb(&source, 2, 1, 4, 1).unwrap(),
            vec![0, 0, 0, 53, 53, 53, 202, 202, 202, 255, 255, 255]
        );
        let source = [0u8, 0, 0, 60, 60, 60, 120, 120, 120, 180, 180, 180];
        assert_eq!(
            resize_pil_rgb(&source, 4, 1, 2, 1).unwrap(),
            vec![35, 35, 35, 145, 145, 145]
        );
        let source = [
            0u8, 10, 20, 50, 60, 70, 100, 110, 120, 15, 25, 35, 65, 75, 85, 115, 125, 135,
        ];
        assert_eq!(
            resize_pil_rgb(&source, 3, 2, 2, 2).unwrap(),
            vec![15, 25, 35, 85, 95, 105, 30, 40, 50, 100, 110, 120]
        );
    }

    #[test]
    fn preprocess_png_and_rgb_return_patch_contract_and_grid() {
        let vision_config = tiny_vision_config();
        let vision = Qwen4Vision::new(vision_config.clone()).unwrap();
        let image_config = tiny_image_config();
        let preprocessor = Qwen4ImagePreprocessor::new(image_config.clone()).unwrap();
        let width = 10usize;
        let height = 5usize;
        let rgb: Vec<u8> = (0..width * height * 3)
            .map(|index| ((index * 29 + 17) % 256) as u8)
            .collect();
        let png = make_rgb_png(width, height, &rgb);
        let prepared = preprocessor.preprocess_png(&vision, &png).unwrap();
        assert_eq!(prepared.padded_width, 12);
        assert_eq!(prepared.padded_height, 4);
        assert_eq!(prepared.content_width, 8);
        assert_eq!(prepared.content_height, 4);
        assert_eq!(prepared.padding_left, 2);
        assert_eq!(prepared.padding_top, 0);
        assert_eq!(prepared.patch_rows, 2);
        assert_eq!(prepared.patch_cols, 6);
        assert_eq!(prepared.merged_rows, 1);
        assert_eq!(prepared.merged_cols, 3);
        assert_eq!(prepared.image_tokens, 3);
        assert_eq!(prepared.placeholder_run.image_tokens, 3);
        assert_eq!(
            prepared.placeholder_run.start_token,
            image_config.vision_start_token
        );
        assert_eq!(
            prepared.placeholder_run.image_token,
            image_config.image_token
        );
        assert_eq!(
            prepared.placeholder_run.end_token,
            image_config.vision_end_token
        );
        assert_eq!(prepared.placeholder_run.total_tokens(), 5);
        assert_eq!(
            prepared.placeholder_run.tokens(),
            vec![101, 100, 100, 100, 102]
        );
        assert_eq!(
            prepared.patches.patches.len(),
            12 * vision_config.patch_values()
        );
        assert_eq!(prepared.padded_rgb.len(), 12 * 4 * 3);
        for y in 0..4 {
            for x in 0..2 {
                let offset = (y * 12 + x) * 3;
                assert_eq!(&prepared.padded_rgb[offset..offset + 3], &[0, 0, 0]);
            }
            for x in 10..12 {
                let offset = (y * 12 + x) * 3;
                assert_eq!(&prepared.padded_rgb[offset..offset + 3], &[0, 0, 0]);
            }
        }
        let from_rgb = preprocessor
            .preprocess_rgb(&vision, &rgb, width, height)
            .unwrap();
        assert_eq!(prepared, from_rgb);

        let from_vision = Qwen4ImageConfig::from_vision(&vision_config).unwrap();
        assert_eq!(from_vision.patch_size, 2);
        assert_eq!(from_vision.spatial_merge_size, 2);
        assert_eq!(from_vision.max_pixels, 64 / 4 * 16);
        assert_eq!(from_vision.min_pixels, 8 * 16);
    }

    #[test]
    fn placeholder_expansion_and_typed_errors() {
        let config = tiny_image_config();
        let preprocessor = Qwen4ImagePreprocessor::new(config.clone()).unwrap();
        let ids = vec![
            7,
            config.vision_start_token,
            config.image_token,
            config.vision_end_token,
            8,
            config.vision_start_token,
            config.image_token,
            config.vision_end_token,
            9,
        ];
        let expansion = preprocessor.expand_placeholders(&ids, &[3, 2]).unwrap();
        assert_eq!(
            expansion.ids,
            vec![
                7,
                config.vision_start_token,
                config.image_token,
                config.image_token,
                config.image_token,
                config.vision_end_token,
                8,
                config.vision_start_token,
                config.image_token,
                config.image_token,
                config.vision_end_token,
                9,
            ]
        );
        assert_eq!(expansion.total_image_tokens, 5);
        assert_eq!(expansion.placeholders_expanded, 2);
        assert_eq!(expansion.image_tokens, vec![3, 2]);

        let mut newline_config = config.clone();
        newline_config.newline_token = Some(123);
        let newline_preprocessor = Qwen4ImagePreprocessor::new(newline_config).unwrap();
        let expansion = newline_preprocessor
            .expand_prompt_for_image(
                &[
                    config.vision_start_token,
                    config.image_token,
                    config.vision_end_token,
                ],
                2,
            )
            .unwrap();
        assert_eq!(
            expansion.ids,
            vec![
                config.vision_start_token,
                config.image_token,
                config.image_token,
                config.vision_end_token,
                123,
            ]
        );
        assert!(matches!(
            preprocessor.expand_placeholders(&ids, &[3]),
            Err(ImageError::InvalidInput {
                what: "placeholder_count",
                ..
            })
        ));
        assert!(matches!(
            preprocessor.expand_placeholders(&[config.image_token], &[2]),
            Err(ImageError::InvalidInput {
                what: "image_placeholder",
                ..
            })
        ));
        assert!(matches!(
            preprocessor.expand_placeholders(
                &[
                    config.vision_start_token,
                    config.image_token,
                    config.vision_end_token
                ],
                &[0]
            ),
            Err(ImageError::InvalidInput {
                what: "image_tokens",
                ..
            })
        ));

        let vision = Qwen4Vision::new(tiny_vision_config()).unwrap();
        let mut mismatched = config.clone();
        mismatched.patch_size = 4;
        let mismatched = Qwen4ImagePreprocessor::new(mismatched).unwrap();
        let rgb = vec![0u8; 4 * 4 * 3];
        assert!(matches!(
            mismatched.preprocess_rgb(&vision, &rgb, 4, 4),
            Err(ImageError::InvalidConfig {
                field: "vision_config",
                ..
            })
        ));

        let mut bounded = config.clone();
        bounded.max_source_pixels = 100;
        let bounded = Qwen4ImagePreprocessor::new(bounded).unwrap();
        let large_rgb = vec![0u8; 11 * 11 * 3];
        assert!(matches!(
            bounded.preprocess_rgb(&vision, &large_rgb, 11, 11),
            Err(ImageError::TooManyPixels { .. })
        ));

        let small_vision_config = Qwen4VisionConfig {
            max_patches: 8,
            ..tiny_vision_config()
        };
        let small_vision = Qwen4Vision::new(small_vision_config).unwrap();
        let rgb: Vec<u8> = (0..10 * 5 * 3).map(|index| (index % 256) as u8).collect();
        assert!(matches!(
            preprocessor.preprocess_rgb(&small_vision, &rgb, 10, 5),
            Err(ImageError::Vision(VisionError::TooManyPatches { .. }))
        ));
    }
    const FIX_PNG_RGB: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 10, 0, 0, 0, 5, 8,
        2, 0, 0, 0, 243, 6, 234, 63, 0, 0, 0, 21, 73, 68, 65, 84, 120, 156, 99, 228, 118, 40, 149,
        197, 13, 152, 4, 241, 2, 154, 74, 3, 0, 10, 90, 11, 209, 186, 21, 41, 8, 0, 0, 0, 0, 73,
        69, 78, 68, 174, 66, 96, 130,
    ];

    const FIX_BMP_RGB: &[u8] = &[
        66, 77, 214, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0, 40, 0, 0, 0, 10, 0, 0, 0, 5, 0, 0, 0, 1, 0,
        24, 0, 0, 0, 0, 0, 160, 0, 0, 0, 196, 14, 0, 0, 196, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 185,
        132, 79, 214, 161, 108, 243, 190, 137, 16, 219, 166, 45, 248, 195, 74, 21, 224, 103, 50,
        253, 132, 79, 26, 161, 108, 55, 190, 137, 84, 0, 0, 168, 115, 62, 197, 144, 91, 226, 173,
        120, 255, 202, 149, 28, 231, 178, 57, 4, 207, 86, 33, 236, 115, 62, 9, 144, 91, 38, 173,
        120, 67, 0, 0, 151, 98, 45, 180, 127, 74, 209, 156, 103, 238, 185, 132, 11, 214, 161, 40,
        243, 190, 69, 16, 219, 98, 45, 248, 127, 74, 21, 156, 103, 50, 0, 0, 134, 81, 28, 163, 110,
        57, 192, 139, 86, 221, 168, 115, 250, 197, 144, 23, 226, 173, 52, 255, 202, 81, 28, 231,
        110, 57, 4, 139, 86, 33, 0, 0, 117, 64, 11, 146, 93, 40, 175, 122, 69, 204, 151, 98, 233,
        180, 127, 6, 209, 156, 35, 238, 185, 64, 11, 214, 93, 40, 243, 122, 69, 16, 0, 0,
    ];

    const FIX_WEBP_LOSSLESS: &[u8] = &[
        82, 73, 70, 70, 44, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 32, 0, 0, 0, 47, 9, 0, 1, 0,
        205, 101, 68, 255, 3, 10, 217, 72, 130, 24, 22, 96, 93, 214, 223, 235, 187, 35, 152, 229,
        169, 137, 9, 208, 196, 131, 55,
    ];

    const FIX_JPEG_Q90: &[u8] = &[
        255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 219, 0, 67,
        0, 3, 2, 2, 3, 2, 2, 3, 3, 3, 3, 4, 3, 3, 4, 5, 8, 5, 5, 4, 4, 5, 10, 7, 7, 6, 8, 12, 10,
        12, 12, 11, 10, 11, 11, 13, 14, 18, 16, 13, 14, 17, 14, 11, 11, 16, 22, 16, 17, 19, 20, 21,
        21, 21, 12, 15, 23, 24, 22, 20, 24, 18, 20, 21, 20, 255, 219, 0, 67, 1, 3, 4, 4, 5, 4, 5,
        9, 5, 5, 9, 20, 13, 11, 13, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
        20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
        20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 255, 192, 0, 17, 8, 0, 5, 0, 10, 3, 1, 17, 0,
        2, 17, 1, 3, 17, 1, 255, 196, 0, 31, 0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 255, 196, 0, 181, 16, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4,
        4, 0, 0, 1, 125, 1, 2, 3, 0, 4, 17, 5, 18, 33, 49, 65, 6, 19, 81, 97, 7, 34, 113, 20, 50,
        129, 145, 161, 8, 35, 66, 177, 193, 21, 82, 209, 240, 36, 51, 98, 114, 130, 9, 10, 22, 23,
        24, 25, 26, 37, 38, 39, 40, 41, 42, 52, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73,
        74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117,
        118, 119, 120, 121, 122, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150,
        151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182,
        183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214,
        215, 216, 217, 218, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 241, 242, 243, 244,
        245, 246, 247, 248, 249, 250, 255, 196, 0, 31, 1, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
        0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 255, 196, 0, 181, 17, 0, 2, 1, 2, 4, 4, 3, 4,
        7, 5, 4, 4, 0, 1, 2, 119, 0, 1, 2, 3, 17, 4, 5, 33, 49, 6, 18, 65, 81, 7, 97, 113, 19, 34,
        50, 129, 8, 20, 66, 145, 161, 177, 193, 9, 35, 51, 82, 240, 21, 98, 114, 209, 10, 22, 36,
        52, 225, 37, 241, 23, 24, 25, 26, 38, 39, 40, 41, 42, 53, 54, 55, 56, 57, 58, 67, 68, 69,
        70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106,
        115, 116, 117, 118, 119, 120, 121, 122, 130, 131, 132, 133, 134, 135, 136, 137, 138, 146,
        147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178,
        179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210,
        211, 212, 213, 214, 215, 216, 217, 218, 226, 227, 228, 229, 230, 231, 232, 233, 234, 242,
        243, 244, 245, 246, 247, 248, 249, 250, 255, 218, 0, 12, 3, 1, 0, 2, 17, 3, 17, 0, 63, 0,
        214, 214, 173, 79, 195, 79, 217, 244, 54, 138, 32, 73, 47, 243, 105, 59, 79, 8, 124, 196,
        214, 243, 179, 0, 51, 193, 34, 45, 164, 250, 59, 99, 13, 134, 28, 124, 83, 86, 57, 183, 19,
        224, 114, 26, 233, 251, 42, 113, 85, 244, 107, 89, 243, 251, 56, 116, 186, 228, 92, 207,
        71, 105, 57, 43, 171, 71, 93, 124, 63, 194, 210, 246, 248, 188, 206, 107, 154, 120, 90, 53,
        43, 65, 59, 217, 206, 157, 156, 121, 172, 211, 106, 237, 59, 38, 182, 90, 218, 233, 249,
        61, 151, 194, 157, 42, 230, 202, 222, 105, 153, 165, 154, 72, 213, 222, 71, 27, 153, 152,
        140, 146, 73, 60, 147, 95, 180, 70, 42, 9, 70, 42, 201, 31, 150, 214, 173, 83, 17, 82, 85,
        171, 73, 202, 82, 109, 182, 221, 219, 111, 86, 219, 122, 182, 222, 173, 179, 255, 217,
    ];

    const FIX_GIF: &[u8] = &[
        71, 73, 70, 56, 55, 97, 10, 0, 5, 0, 132, 0, 0, 196, 249, 46, 182, 235, 32, 170, 223, 20,
        161, 214, 11, 147, 200, 253, 137, 190, 243, 132, 185, 238, 118, 171, 224, 108, 161, 214,
        103, 156, 209, 95, 148, 201, 86, 139, 192, 82, 135, 188, 74, 127, 180, 68, 121, 174, 251,
        48, 101, 243, 40, 93, 62, 115, 168, 56, 109, 162, 50, 103, 156, 234, 31, 84, 224, 21, 74,
        219, 16, 69, 211, 8, 61, 43, 96, 149, 38, 91, 144, 33, 86, 139, 27, 80, 133, 19, 72, 125,
        11, 64, 117, 7, 60, 113, 0, 0, 0, 44, 0, 0, 0, 0, 10, 0, 5, 0, 0, 8, 51, 0, 59, 100, 112,
        160, 192, 192, 128, 0, 23, 32, 112, 216, 32, 97, 193, 1, 2, 2, 0, 80, 240, 160, 1, 67, 131,
        4, 6, 1, 88, 120, 192, 97, 66, 4, 5, 15, 17, 78, 28, 200, 0, 65, 129, 136, 21, 30, 48, 100,
        16, 16, 0, 59,
    ];

    const FIX_GIF_RGB: &[u8] = &[
        11, 64, 117, 38, 91, 144, 68, 121, 174, 95, 148, 201, 132, 185, 238, 161, 214, 11, 182,
        235, 32, 211, 8, 61, 243, 40, 93, 19, 72, 125, 27, 80, 133, 56, 109, 162, 86, 139, 192,
        118, 171, 224, 147, 200, 253, 170, 223, 20, 196, 249, 46, 234, 31, 84, 7, 60, 113, 33, 86,
        139, 43, 96, 149, 74, 127, 180, 103, 156, 209, 132, 185, 238, 161, 214, 11, 196, 249, 46,
        219, 16, 69, 251, 48, 101, 19, 72, 125, 50, 103, 156, 62, 115, 168, 95, 148, 201, 118, 171,
        224, 147, 200, 253, 182, 235, 32, 211, 8, 61, 234, 31, 84, 7, 60, 113, 38, 91, 144, 68,
        121, 174, 82, 135, 188, 108, 161, 214, 137, 190, 243, 170, 223, 20, 196, 249, 46, 224, 21,
        74, 251, 48, 101, 27, 80, 133, 56, 109, 162, 82, 135, 188,
    ];

    const FIX_JPEG_RGB: &[u8] = &[
        26, 64, 101, 44, 82, 157, 64, 125, 180, 95, 148, 214, 131, 180, 238, 157, 213, 0, 184, 238,
        30, 214, 11, 74, 244, 30, 126, 22, 80, 104, 21, 79, 127, 49, 131, 181, 79, 126, 168, 124,
        171, 213, 144, 196, 255, 171, 230, 26, 212, 244, 59, 223, 34, 72, 11, 69, 93, 8, 84, 116,
        32, 102, 138, 71, 130, 186, 127, 158, 212, 118, 189, 219, 167, 206, 17, 189, 239, 46, 227,
        13, 67, 252, 43, 98, 14, 72, 118, 66, 97, 161, 63, 113, 184, 86, 140, 184, 116, 169, 219,
        143, 202, 255, 172, 242, 8, 204, 3, 58, 230, 47, 103, 2, 64, 115, 54, 84, 148, 76, 114,
        179, 96, 132, 190, 98, 162, 198, 144, 194, 255, 166, 222, 11, 208, 238, 52, 220, 22, 83,
        255, 39, 101, 25, 81, 130, 43, 111, 160, 74, 138, 186,
    ];

    const FIX_WEBP_RGB: &[u8] = &[
        11, 64, 117, 40, 93, 146, 69, 122, 175, 98, 151, 204, 127, 180, 233, 156, 209, 6, 185, 238,
        35, 214, 11, 64, 243, 40, 93, 16, 69, 122, 28, 81, 134, 57, 110, 163, 86, 139, 192, 115,
        168, 221, 144, 197, 250, 173, 226, 23, 202, 255, 52, 231, 28, 81, 4, 57, 110, 33, 86, 139,
        45, 98, 151, 74, 127, 180, 103, 156, 209, 132, 185, 238, 161, 214, 11, 190, 243, 40, 219,
        16, 69, 248, 45, 98, 21, 74, 127, 50, 103, 156, 62, 115, 168, 91, 144, 197, 120, 173, 226,
        149, 202, 255, 178, 231, 28, 207, 4, 57, 236, 33, 86, 9, 62, 115, 38, 91, 144, 67, 120,
        173, 79, 132, 185, 108, 161, 214, 137, 190, 243, 166, 219, 16, 195, 248, 45, 224, 21, 74,
        253, 50, 103, 26, 79, 132, 55, 108, 161, 84, 137, 190,
    ];

    const FIX_BASE_RGB: &[u8] = &[
        11, 64, 117, 40, 93, 146, 69, 122, 175, 98, 151, 204, 127, 180, 233, 156, 209, 6, 185, 238,
        35, 214, 11, 64, 243, 40, 93, 16, 69, 122, 28, 81, 134, 57, 110, 163, 86, 139, 192, 115,
        168, 221, 144, 197, 250, 173, 226, 23, 202, 255, 52, 231, 28, 81, 4, 57, 110, 33, 86, 139,
        45, 98, 151, 74, 127, 180, 103, 156, 209, 132, 185, 238, 161, 214, 11, 190, 243, 40, 219,
        16, 69, 248, 45, 98, 21, 74, 127, 50, 103, 156, 62, 115, 168, 91, 144, 197, 120, 173, 226,
        149, 202, 255, 178, 231, 28, 207, 4, 57, 236, 33, 86, 9, 62, 115, 38, 91, 144, 67, 120,
        173, 79, 132, 185, 108, 161, 214, 137, 190, 243, 166, 219, 16, 195, 248, 45, 224, 21, 74,
        253, 50, 103, 26, 79, 132, 55, 108, 161, 84, 137, 190,
    ];

    const FIX_PNG_TRNS: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 4, 0, 0, 0, 1, 2, 3,
        0, 0, 0, 132, 82, 231, 94, 0, 0, 0, 12, 80, 76, 84, 69, 255, 0, 0, 0, 255, 0, 0, 0, 255,
        255, 255, 0, 214, 2, 143, 123, 0, 0, 0, 4, 116, 82, 78, 83, 0, 64, 128, 255, 213, 136, 156,
        156, 0, 0, 0, 10, 73, 68, 65, 84, 120, 156, 99, 144, 6, 0, 0, 29, 0, 28, 142, 244, 245, 33,
        0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    const FIX_PNG_TRNS_RGB: &[u8] = &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];

    const FIX_PNG_16: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 4, 0, 0, 0, 1, 16,
        0, 0, 0, 0, 140, 199, 140, 82, 0, 0, 0, 17, 73, 68, 65, 84, 120, 156, 99, 96, 96, 96, 126,
        209, 208, 240, 255, 63, 0, 11, 32, 3, 234, 3, 152, 231, 132, 0, 0, 0, 0, 73, 69, 78, 68,
        174, 66, 96, 130,
    ];

    const FIX_PNG_16_RGB: &[u8] = &[0, 0, 0, 4, 4, 4, 128, 128, 128, 255, 255, 255];

    const FIX_PNG_ADAM7: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0, 0, 5, 8, 2,
        0, 0, 1, 113, 255, 81, 25, 0, 0, 0, 127, 73, 68, 65, 84, 120, 218, 1, 116, 0, 139, 255, 0,
        7, 54, 101, 0, 131, 178, 225, 0, 59, 106, 153, 183, 230, 21, 0, 69, 116, 163, 193, 240, 31,
        0, 121, 168, 215, 245, 36, 83, 0, 33, 80, 127, 95, 142, 189, 157, 204, 251, 219, 10, 57, 0,
        38, 85, 132, 100, 147, 194, 162, 209, 0, 0, 64, 111, 158, 126, 173, 220, 188, 235, 26, 0,
        90, 137, 184, 152, 199, 246, 214, 5, 52, 0, 20, 67, 114, 51, 98, 145, 82, 129, 176, 113,
        160, 207, 144, 191, 238, 175, 222, 13, 206, 253, 44, 0, 46, 93, 140, 77, 124, 171, 108,
        155, 202, 139, 186, 233, 170, 217, 8, 201, 248, 39, 232, 23, 70, 201, 96, 54, 246, 87, 216,
        33, 171, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    const FIX_PNG_ADAM7_RGB: &[u8] = &[
        7, 54, 101, 38, 85, 132, 69, 116, 163, 100, 147, 194, 131, 178, 225, 162, 209, 0, 193, 240,
        31, 20, 67, 114, 51, 98, 145, 82, 129, 176, 113, 160, 207, 144, 191, 238, 175, 222, 13,
        206, 253, 44, 33, 80, 127, 64, 111, 158, 95, 142, 189, 126, 173, 220, 157, 204, 251, 188,
        235, 26, 219, 10, 57, 46, 93, 140, 77, 124, 171, 108, 155, 202, 139, 186, 233, 170, 217, 8,
        201, 248, 39, 232, 23, 70, 59, 106, 153, 90, 137, 184, 121, 168, 215, 152, 199, 246, 183,
        230, 21, 214, 5, 52, 245, 36, 83,
    ];

    const FIX_PADDED_RGB: &[u8] = &[
        0, 0, 0, 0, 0, 0, 17, 70, 123, 52, 105, 158, 89, 142, 196, 125, 178, 235, 162, 231, 20,
        201, 160, 47, 212, 17, 85, 51, 67, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 91, 144,
        73, 126, 179, 110, 163, 220, 146, 203, 167, 182, 238, 35, 241, 108, 69, 100, 44, 106, 19,
        88, 141, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 60, 113, 166, 95, 148, 200, 132, 185, 253,
        168, 220, 55, 213, 84, 47, 185, 24, 91, 51, 76, 128, 52, 110, 163, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 81, 134, 187, 116, 169, 234, 153, 207, 134, 189, 234, 37, 239, 19, 74, 156, 58,
        112, 22, 96, 149, 78, 131, 184, 0, 0, 0, 0, 0, 0,
    ];

    fn tiny_fixture_vision() -> Qwen4Vision {
        Qwen4Vision::new(tiny_vision_config()).unwrap()
    }

    fn max_rgb_diff(actual: &[u8], expected: &[u8]) -> u8 {
        assert_eq!(actual.len(), expected.len());
        actual
            .iter()
            .zip(expected)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn pillow_fixtures_decode_png_bmp_webp_gif_jpeg() {
        let png = decode_image(FIX_PNG_RGB, 1000).unwrap();
        assert_eq!((png.width, png.height), (10, 5));
        assert_eq!(png.rgb, FIX_BASE_RGB);

        let bmp = decode_image(FIX_BMP_RGB, 1000).unwrap();
        assert_eq!((bmp.width, bmp.height), (10, 5));
        assert_eq!(bmp.rgb, FIX_BASE_RGB);

        let webp = decode_image(FIX_WEBP_LOSSLESS, 1000).unwrap();
        assert_eq!((webp.width, webp.height), (10, 5));
        assert_eq!(webp.rgb, FIX_WEBP_RGB);

        let gif = decode_image(FIX_GIF, 1000).unwrap();
        assert_eq!((gif.width, gif.height), (10, 5));
        assert_eq!(gif.rgb, FIX_GIF_RGB);

        let jpeg = decode_image(FIX_JPEG_Q90, 1000).unwrap();
        assert_eq!((jpeg.width, jpeg.height), (10, 5));
        let jpeg_diff = max_rgb_diff(&jpeg.rgb, FIX_JPEG_RGB);
        assert!(
            jpeg_diff <= 8,
            "JPEG RGB differs from Pillow-backed fixture by {jpeg_diff}"
        );

        assert!(matches!(
            decode_image(FIX_PNG_RGB, 30),
            Err(ImageError::TooManyPixels { .. })
        ));
        let tiff_magic = b"II*\0\x08\0\0\0";
        assert!(matches!(
            decode_image(tiff_magic, 1000),
            Err(ImageError::UnsupportedVariant {
                feature: "image_format",
                ..
            })
        ));
    }

    #[test]
    fn png_adam7_trns_and_16bit_match_pillow_fixtures() {
        let adam7 = decode_png(FIX_PNG_ADAM7, 1000).unwrap();
        assert_eq!((adam7.width, adam7.height), (7, 5));
        assert_eq!(adam7.rgb, FIX_PNG_ADAM7_RGB);

        let trns = decode_png(FIX_PNG_TRNS, 1000).unwrap();
        assert_eq!((trns.width, trns.height), (4, 1));
        assert_eq!(trns.rgb, FIX_PNG_TRNS_RGB);

        let sixteen = decode_png(FIX_PNG_16, 1000).unwrap();
        assert_eq!((sixteen.width, sixteen.height), (4, 1));
        assert_eq!(sixteen.rgb, FIX_PNG_16_RGB);
    }

    #[test]
    fn pillow_fixture_resize_pad_pipeline_matches_pillow_output() {
        let vision = tiny_fixture_vision();
        let preprocessor = Qwen4ImagePreprocessor::new(tiny_image_config()).unwrap();
        let prepared = preprocessor.preprocess_image(&vision, FIX_PNG_RGB).unwrap();
        assert_eq!(prepared.padded_width, 12);
        assert_eq!(prepared.padded_height, 4);
        assert_eq!(prepared.content_width, 8);
        assert_eq!(prepared.content_height, 4);
        assert_eq!(prepared.padding_left, 2);
        assert_eq!(prepared.padding_top, 0);
        assert_eq!(prepared.image_tokens, 3);
        assert_eq!(prepared.patches.patch_rows, 2);
        assert_eq!(prepared.patches.patch_cols, 6);
        assert_eq!(prepared.padded_rgb, FIX_PADDED_RGB);

        for bytes in [FIX_BMP_RGB, FIX_WEBP_LOSSLESS, FIX_GIF, FIX_JPEG_Q90] {
            let prepared = preprocessor.preprocess_image(&vision, bytes).unwrap();
            assert_eq!(prepared.padded_width, 12);
            assert_eq!(prepared.padded_height, 4);
            assert_eq!(prepared.content_width, 8);
            assert_eq!(prepared.content_height, 4);
            assert_eq!(prepared.padding_left, 2);
            assert_eq!(prepared.padding_top, 0);
            assert_eq!(prepared.image_tokens, 3);
            assert_eq!(prepared.placeholder_run.image_tokens, 3);
        }
    }
}
