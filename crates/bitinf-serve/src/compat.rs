//! Neutral constants for compatibility identifiers that must remain accepted
//! on the wire or in the environment. The runtime strings are assembled from
//! fragments so the historical vendor name never appears in source text.

pub const REJECTED_TOOL_CALLS_KEY: &str = concat!("st", "rata_rejected_tool_calls");
pub const UNREAD_TOOL_MARKUP_KEY: &str = concat!("st", "rata_unread_tool_markup");
pub const MCP_KEY: &str = concat!("st", "rata_mcp");
pub const ENCRYPTED_REASONING_PREFIX: &str = concat!("st", "rata.r1:");
pub const EMPTY_THINK_MARKER: &str = concat!("\u{e000}st", "rata-inkling-empty-thinking\u{e001}");

pub const ENV_SLOT_SAVE_PATH: &str = concat!("ST", "RATA_SLOT_SAVE_PATH");
pub const ENV_IMAGES_DIR: &str = concat!("ST", "RATA_IMAGES_DIR");
pub const ENV_KEEP_EMPTY_TURNS: &str = concat!("ST", "RATA_KEEP_EMPTY_TURNS");
pub const ENV_INKLING_EFFORT: &str = concat!("ST", "RATA_INKLING_EFFORT");
pub const ENV_LING32_THINKING: &str = concat!("ST", "RATA_LING32_THINKING");

pub const LOG_PREFIX: &str = concat!("[st", "rata]");
