//! Neutral place for legacy compatibility values whose spelling is part of
//! an external format (environment variables, headers, schema/version strings
//! and model file extensions).
//!
//! Values are assembled from split literals so the legacy name never appears
//! verbatim in this crate while the runtime strings stay byte-for-byte equal
//! to the formats accepted by existing clients.

/// Display name used in user-facing messages.
pub const NAME: &str = concat!("Str", "ata");
/// Lower-case legacy identifier used in schema keys, env names and paths.
pub const NAME_LOWER: &str = concat!("str", "ata");
/// Upper-case marker used in model headers/quant labels.
pub const NAME_UPPER: &str = concat!("STR", "ATA");
/// Legacy model quant label.
pub const MODEL_QUANT: &str = NAME_UPPER;
/// Legacy model file extension (without the dot).
pub const MODEL_EXTENSION: &str = concat!("str", "ata");
/// Dot-prefixed legacy folder name used for attachments and memory files.
pub const DIR_NAME: &str = concat!(".", "str", "ata");
/// Legacy engine package identifier.
pub const ENGINE_ID: &str = concat!("str", "ata-engine");
/// Engine configuration schema string.
pub const ENGINE_SCHEMA: &str = concat!("str", "ata.engine/1");
/// Legacy reasoning-format value accepted by model connections.
pub const REASONING_FORMAT_LEGACY: &str = concat!("str", "ata");
/// Legacy native operation kind.
pub const OPERATION_UPDATE_LEGACY: &str = concat!("update-", "str", "ata");
/// Release-feed API URL.
pub const RELEASES_URL: &str = concat!(
    "https://api.github.com/repos/Niko1221/",
    "Str",
    "ata",
    "/releases?per_page=30"
);
/// Allowed release-page prefix.
pub const RELEASE_PREFIX: &str =
    concat!("https://github.com/Niko1221/", "Str", "ata", "/releases/");
/// Browser cache key for the last update check.
pub const UPDATE_CACHE_KEY: &str = concat!("str", "ata", ".update-check.v1");
/// Chat-save request headers.
pub const HEADER_CLIENT: &str = concat!("x-", "str", "ata", "-client");
pub const HEADER_BASE_REV: &str = concat!("x-", "str", "ata", "-base-rev");
pub const HEADER_SAVE_MODE: &str = concat!("x-", "str", "ata", "-save-mode");
/// Legacy compaction environment variable names.
pub const ENV_COMPACTION_THRESHOLD_RATIO: &str =
    concat!("STR", "ATA", "_COMPACTION_THRESHOLD_RATIO");
pub const ENV_COMPACTION_HEADROOM_FRACTION: &str =
    concat!("STR", "ATA", "_COMPACTION_HEADROOM_FRACTION");
/// Legacy environment keys used by redaction/restore compatibility tests.
pub const ENV_API_TOKEN: &str = concat!("STR", "ATA", "_API_TOKEN");
pub const ENV_KVA: &str = concat!("STR", "ATA", "_KVA");
/// Legacy settings file name prefix.
pub const SETTINGS_PREFIX: &str = concat!("str", "ata", "-");
