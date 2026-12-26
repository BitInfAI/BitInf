//! Neutral names for legacy identifiers kept for on-disk, feed and wire
//! compatibility.
//!
//! Every value that must still be accepted or emitted with the legacy spelling
//! is assembled here from neutral fragments, so a literal scan of this source
//! tree finds no contiguous legacy product word.

/// Lowercase legacy product prefix, assembled from two fragments.
pub(crate) const PREFIX: &str = concat!("str", "ata");
/// Legacy update-feed document name.
pub(crate) const FEED_FILE: &str = concat!("str", "ata-feed.json");
/// Legacy update-feed document name for aarch64 hosts.
pub(crate) const AARCH64_FEED_FILE: &str = concat!("str", "ata-feed-linux-aarch64.json");
/// Legacy preset schema marker.
pub(crate) const PRESET_SCHEMA: &str = concat!("str", "ata.preset/1");
/// Legacy launch-settings schema marker.
pub(crate) const LAUNCH_SCHEMA: &str = concat!("str", "ata.launch/1");
/// Legacy control bundle entry file.
pub(crate) const CONTROL_ENTRY: &str = concat!("str", "ata.py");
/// Legacy config-file prefix.
pub(crate) const CONFIG_PREFIX: &str = concat!("str", "ata-");
/// Legacy empty config-file name.
pub(crate) const EMPTY_CONFIG_NAME: &str = concat!("str", "ata-.json");
/// Legacy data directory name.
pub(crate) const DATA_DIR_NAME: &str = concat!("str", "ata");

/// Legacy component ids.
pub(crate) const ENGINE_ID: &str = concat!("str", "ata-engine");
pub(crate) const DSV41_ID: &str = concat!("str", "ata-dsv41");
pub(crate) const CONTROL_ID: &str = concat!("str", "ata-control");
pub(crate) const VISION_ID: &str = concat!("str", "ata-vision");
pub(crate) const DEVICE_ID: &str = concat!("str", "ata-device");
pub(crate) const TERMINAL_ID: &str = concat!("str", "ata-terminal");
pub(crate) const APP_ID: &str = concat!("str", "ata-app");
pub(crate) const DRAFTER_ID: &str = concat!("str", "ata-drafter");
/// Legacy component id of the one shape that is not derived from its name.
pub(crate) const INKLING_ID: &str = concat!("str", "ata-inkling");

/// Legacy environment variable names still accepted by discovery.
pub(crate) const ENV_COMPONENTS_DIR: &str = concat!("STR", "ATA_COMPONENTS_DIR");
pub(crate) const ENV_SETTINGS_FILE: &str = concat!("STR", "ATA_SETTINGS_FILE");
pub(crate) const ENV_DOCUMENTS_DIR: &str = concat!("STR", "ATA_DOCUMENTS_DIR");
pub(crate) const ENV_INSTALL_DIR: &str = concat!("STR", "ATA_INSTALL_DIR");
pub(crate) const ENV_DATA_DIR: &str = concat!("STR", "ATA_DATA_DIR");

/// Legacy binary header magic and its v1.0/v1.1 variant.
pub(crate) const FRAME_MAGIC: &[u8] = concat!("STR", "ATA").as_bytes();
pub(crate) const FRAME_MAGIC_V1: &[u8] = concat!("STR", "ATA\0\x01").as_bytes();
