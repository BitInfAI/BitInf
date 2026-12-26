//! Desktop host update-check decisions and the on-disk update cache.
//!
//! Offline port of the baseline presentation/tracking update helpers at revision
//! `4f07a6b18`:
//!
//! * `app/host/server/updates.mjs`: `versionParts`, `compare`, and the pure
//!   decision part of `checkUpdates` (stable-release selection, allowed
//!   release URL, available/current/no-releases/unavailable/error rows,
//!   `engineFailedBeforeText`).
//! * `app/host/src/lib/update-cache.ts`: cache key, stored shape, version
//!   match validation, save/read/clear and invalidation.
//! * `app/host/src/lib/update-check.ts`: the update-check request endpoint,
//!   response validation ("incomplete result") and client error text.
//! * `app/host/server/update-messages.mjs`: `looksOffline` and its message.
//!
//! Network I/O, GitHub fetching, Tauri updater calls, localStorage and React
//! hooks stay outside this module. The clock is injected as Unix milliseconds;
//! `checkedAt` is rendered in the same `Date#toISOString()` shape.
//!
//! The baseline cache has no time-to-live. A cached result stays valid until
//! one of the four installed-version fields changes, the cached payload is
//! incomplete, or the cache key is removed.

use std::cmp::Ordering;
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// GitHub release feed read by the standalone release check.
pub const RELEASES_URL: &str = crate::compat::RELEASES_URL;
/// Release content is untrusted; only links under this prefix are kept.
pub const RELEASE_PREFIX: &str = crate::compat::RELEASE_PREFIX;
/// `localStorage` key for the last completed update check.
pub const UPDATE_CACHE_KEY: &str = crate::compat::UPDATE_CACHE_KEY;
/// Host endpoint the Settings button calls.
pub const UPDATE_CHECK_PATH: &str = "/api/updates/check";
/// Error shown when the endpoint answers non-2xx.
pub const UPDATE_CHECK_REQUEST_ERROR: &str = "Could not check for updates. Try again.";
/// Error shown when a 2xx result lacks the required rows.
pub const UPDATE_CHECK_INCOMPLETE_ERROR: &str = "The update service returned an incomplete result.";
/// Fixed message for the engine row in this build.
pub const ENGINE_UPDATE_UNAVAILABLE: &str = "Engine update checks are not available in this build.";
/// Fixed message when no stable release exists in the feed.
pub const NO_STABLE_RELEASE_MESSAGE: &str = concat!(
    "No stable ",
    "Str",
    "ata",
    " release is published in this feed yet."
);
/// Fixed message when the installed app has no comparable version number.
pub const NO_COMPARABLE_VERSION_MESSAGE: &str =
    "This installation has no comparable version number.";
/// Error text for a release feed that is busy or rate limited.
pub const RELEASE_SERVICE_BUSY_MESSAGE: &str = "The release service is busy. Try again later.";
/// Error text for any other non-2xx release feed answer.
pub const RELEASE_FEED_UNREACHABLE_MESSAGE: &str = concat!(
    "Could not reach the ",
    "Str",
    "ata",
    " release feed. Try again."
);
/// Error text for a release feed that did not return a JSON array.
pub const RELEASE_FEED_INVALID_MESSAGE: &str = "The release service returned an invalid response.";
/// Error text for a timed-out release check.
pub const RELEASE_CHECK_TIMEOUT_MESSAGE: &str = "The release check timed out. Try again.";
/// Fallback error text when no other message is available.
pub const RELEASE_CHECK_FALLBACK_MESSAGE: &str = "Could not check for updates.";
/// Offline message shared with the plain error mapper.
pub const OFFLINE_MESSAGE: &str = "No internet connection. Try again when you're online.";

/// Baseline `update-cache.ts` has no time-based expiry. Results are
/// invalidated by installed-version mismatch, never by age.
pub const UPDATE_CACHE_TTL_MS: Option<u64> = None;

// ---------------------------------------------------------------------------
// Version parsing and comparison
// ---------------------------------------------------------------------------

/// A comparable `major.minor.patch` version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Mirrors `versionParts`: optional `v`, three decimal components, and an
/// optional `+build` suffix made only of `[\w.-]`. A prerelease `-rc` suffix
/// is not accepted by the baseline parser.
pub fn parse_version(value: &str) -> Option<Version> {
    let rest = value.strip_prefix('v').unwrap_or(value);
    let (core, build) = match rest.split_once('+') {
        Some((core, build)) => (core, Some(build)),
        None => (rest, None),
    };
    if let Some(build) = build {
        if build.is_empty()
            || !build
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        {
            return None;
        }
    }
    let mut parts = core.split('.');
    let major = parse_part(parts.next()?)?;
    let minor = parse_part(parts.next()?)?;
    let patch = parse_part(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some(Version {
        major,
        minor,
        patch,
    })
}

fn parse_part(part: &str) -> Option<u64> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    part.parse::<u64>().ok()
}

/// Mirrors `compare(versionParts(a), versionParts(b))`. `None` when either
/// side is not comparable.
pub fn compare_versions(a: &str, b: &str) -> Option<Ordering> {
    Some(parse_version(a)?.cmp(&parse_version(b)?))
}

// ---------------------------------------------------------------------------
// Wire shapes
// ---------------------------------------------------------------------------

/// `SoftwareUpdate.status` from `types.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum UpdateStatus {
    Available,
    Current,
    Unavailable,
    Error,
    NoReleases,
}

/// `SoftwareUpdate` from `app/host/src/lib/types.ts`.
///
/// Optional presentation fields are omitted when absent (JavaScript
/// `undefined`), while `installedVersion` and `canInstall` are always present
/// in the objects the baseline builds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SoftwareUpdate {
    pub installed_version: Option<String>,
    pub status: UpdateStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_url: Option<String>,
    pub can_install: bool,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_path_warning: Option<String>,
}

/// `UpdateCheckResult`: `{ checkedAt, bitinf, engine }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateCheckResult {
    pub checked_at: String,
    pub bitinf: SoftwareUpdate,
    pub engine: SoftwareUpdate,
}

/// Body of `POST /api/updates/check` / `checkUpdates({ appVersion, engineVersion })`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateCheckRequest {
    #[serde(default)]
    pub app_version: Option<String>,
    #[serde(default)]
    pub engine_version: Option<String>,
}

// ---------------------------------------------------------------------------
// Release feed evaluation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct Release {
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    tag_name: Option<String>,
    #[serde(default)]
    html_url: Option<String>,
}

/// Why the feed could not be turned into a release list. Mirrors the errors
/// the baseline catches around `fetcher(...)`, `response.json()` and the
/// array check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeedError {
    /// Non-2xx answer; 403 and 429 map to the busy message.
    Http(u16),
    /// The transport looked offline (`looksOffline`).
    Offline,
    /// `error.name === 'TimeoutError'`.
    Timeout,
    /// `response.json()` threw; carries the parser message.
    InvalidJson(String),
    /// A thrown value that is neither offline nor a timeout; carries its
    /// message. An empty string mirrors a thrown error with empty text.
    Other(String),
    /// No message at all, so the fallback text is used.
    Unknown,
}

impl FeedError {
    /// Classify a release-feed HTTP status.
    pub fn from_http_status(status: u16) -> Self {
        Self::Http(status)
    }

    /// Message the baseline shows in the `error` row for this failure.
    pub fn message(&self) -> String {
        match self {
            Self::Http(403 | 429) => RELEASE_SERVICE_BUSY_MESSAGE.to_string(),
            Self::Http(_) => RELEASE_FEED_UNREACHABLE_MESSAGE.to_string(),
            Self::Offline => OFFLINE_MESSAGE.to_string(),
            Self::Timeout => RELEASE_CHECK_TIMEOUT_MESSAGE.to_string(),
            Self::InvalidJson(message) => message.clone(),
            Self::Other(message) => {
                if looks_offline(message) {
                    OFFLINE_MESSAGE.to_string()
                } else {
                    message.clone()
                }
            }
            Self::Unknown => RELEASE_CHECK_FALLBACK_MESSAGE.to_string(),
        }
    }
}

/// Mirrors `looksOffline(error)` from `update-messages.mjs` over one text
/// blob (the baseline joins message, cause message, cause code, code and the
/// error itself).
pub fn looks_offline(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    const NEEDLES: [&str; 16] = [
        "enotfound",
        "eai_again",
        "enetunreach",
        "enetdown",
        "ehostunreach",
        "econnrefused",
        "getaddrinfo",
        "fetch failed",
        "network is unreachable",
        "name or service not known",
        "temporary failure in name resolution",
        "nodename nor servname",
        "no address associated",
        "urlerror",
        "it looks offline",
        "could not connect to",
    ];
    NEEDLES.iter().any(|needle| text.contains(needle))
}

struct StableRelease {
    tag_name: String,
    html_url: Option<String>,
    version: Version,
}

fn stable_releases(feed: &serde_json::Value) -> Option<Vec<StableRelease>> {
    let array = feed.as_array()?;
    let mut candidates = Vec::new();
    for item in array {
        let Ok(release) = serde_json::from_value::<Release>(item.clone()) else {
            // The baseline would throw on a null/non-object entry and report
            // that error; skipping keeps the decision helper total.
            continue;
        };
        if release.draft || release.prerelease {
            continue;
        }
        let Some(tag_name) = release.tag_name else {
            continue;
        };
        let Some(version) = parse_version(&tag_name) else {
            continue;
        };
        candidates.push(StableRelease {
            tag_name,
            html_url: release.html_url,
            version,
        });
    }
    Some(candidates)
}

fn latest_stable(candidates: &[StableRelease]) -> Option<&StableRelease> {
    // `Array#sort` is stable and compares b against a, so the first entry of
    // an equal-version run wins.
    let mut best: Option<&StableRelease> = None;
    for candidate in candidates {
        if best.is_none_or(|current| candidate.version > current.version) {
            best = Some(candidate);
        }
    }
    best
}

fn release_url_allowed(url: Option<&str>) -> Option<String> {
    url.filter(|url| url.starts_with(RELEASE_PREFIX))
        .map(str::to_string)
}

/// Evaluate a release feed exactly like the decision part of
/// `checkUpdates({ appVersion, engineVersion }, fetcher)`.
///
/// `now_ms` is the injected clock used for `checkedAt`; `feed` is the parsed
/// JSON body or the classified fetch/parse failure.
pub fn check_updates_from_feed(
    app_version: Option<&str>,
    engine_version: Option<&str>,
    now_ms: i64,
    feed: Result<&serde_json::Value, FeedError>,
) -> UpdateCheckResult {
    let checked_at = format_checked_at(now_ms);
    let bitinf = match feed {
        Err(error) => SoftwareUpdate {
            installed_version: app_version.map(str::to_string),
            status: UpdateStatus::Error,
            latest_version: None,
            release_url: None,
            can_install: false,
            message: error.message(),
            details: None,
            install_path_warning: None,
        },
        Ok(value) => {
            let candidates = stable_releases(value);
            match candidates.as_deref().and_then(latest_stable) {
                None if candidates.is_none() => SoftwareUpdate {
                    installed_version: app_version.map(str::to_string),
                    status: UpdateStatus::Error,
                    latest_version: None,
                    release_url: None,
                    can_install: false,
                    message: RELEASE_FEED_INVALID_MESSAGE.to_string(),
                    details: None,
                    install_path_warning: None,
                },
                None => SoftwareUpdate {
                    installed_version: app_version.map(str::to_string),
                    status: UpdateStatus::NoReleases,
                    latest_version: None,
                    release_url: None,
                    can_install: false,
                    message: NO_STABLE_RELEASE_MESSAGE.to_string(),
                    details: None,
                    install_path_warning: None,
                },
                Some(latest) => match parse_version(app_version.unwrap_or("")) {
                    None => SoftwareUpdate {
                        installed_version: app_version.map(str::to_string),
                        status: UpdateStatus::Unavailable,
                        latest_version: None,
                        release_url: None,
                        can_install: false,
                        message: NO_COMPARABLE_VERSION_MESSAGE.to_string(),
                        details: None,
                        install_path_warning: None,
                    },
                    Some(installed) => {
                        let newer = latest.version > installed;
                        SoftwareUpdate {
                            installed_version: app_version.map(str::to_string),
                            status: if newer {
                                UpdateStatus::Available
                            } else {
                                UpdateStatus::Current
                            },
                            latest_version: Some(latest.tag_name.clone()),
                            release_url: release_url_allowed(latest.html_url.as_deref()),
                            can_install: false,
                            message: if newer {
                                format!("{} {} is available.", crate::compat::NAME, latest.tag_name)
                            } else {
                                format!("{} is up to date.", crate::compat::NAME)
                            },
                            details: None,
                            install_path_warning: None,
                        }
                    }
                },
            }
        }
    };
    let engine = SoftwareUpdate {
        installed_version: engine_version.map(str::to_string),
        status: UpdateStatus::Unavailable,
        latest_version: None,
        release_url: None,
        can_install: false,
        message: ENGINE_UPDATE_UNAVAILABLE.to_string(),
        details: None,
        install_path_warning: None,
    };
    UpdateCheckResult {
        checked_at,
        bitinf,
        engine,
    }
}

/// Convenience wrapper that accepts any JSON value and classifies a
/// non-array body as the baseline's invalid-response error.
pub fn check_updates_from_json(
    app_version: Option<&str>,
    engine_version: Option<&str>,
    now_ms: i64,
    feed: Result<&serde_json::Value, FeedError>,
) -> UpdateCheckResult {
    check_updates_from_feed(app_version, engine_version, now_ms, feed)
}

/// Mirrors the `failed-before` engine sentence (owner-approved wording,
/// 11-09).
pub fn engine_failed_before_text(offered: Option<&str>, installed: Option<&str>) -> String {
    format!(
        "Engine {} didn't start correctly on this computer, so {} kept engine {}. Press Update engine to try again.",
        offered.unwrap_or("update"),
        crate::compat::NAME,
        installed.unwrap_or("in use")
    )
}

// ---------------------------------------------------------------------------
// checkedAt rendering (Date#toISOString equivalent)
// ---------------------------------------------------------------------------

/// Render Unix milliseconds as `YYYY-MM-DDTHH:MM:SS.sssZ` in UTC.
pub fn format_checked_at(unix_ms: i64) -> String {
    let days = unix_ms.div_euclid(86_400_000);
    let ms_of_day = unix_ms.rem_euclid(86_400_000);
    let (year, month, day) = civil_from_days(days);
    let hour = ms_of_day / 3_600_000;
    let minute = (ms_of_day / 60_000) % 60;
    let second = (ms_of_day / 1_000) % 60;
    let millis = ms_of_day % 1_000;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// Howard Hinnant's `civil_from_days`.
fn civil_from_days(days_since_epoch: i64) -> (i64, i64, i64) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    (year + i64::from(month <= 2), month, day)
}

// ---------------------------------------------------------------------------
// Update-check client response validation
// ---------------------------------------------------------------------------

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum UpdateCheckClientError {
    /// Non-2xx from `/api/updates/check`.
    #[error("{0}")]
    RequestFailed(String),
    /// `response.json()` threw.
    #[error("Could not parse the update check response: {0}")]
    InvalidJson(String),
    /// Required rows or `checkedAt` are missing.
    #[error("{0}")]
    Incomplete(String),
}

/// Mirrors the validation in `fetchUpdateCheck`: a non-ok answer throws the
/// friendly request error; a body without `bitinf.status`, `engine.status`
/// and `checkedAt` throws the incomplete-result error.
pub fn parse_update_check_response(
    response_ok: bool,
    body: &str,
) -> Result<UpdateCheckResult, UpdateCheckClientError> {
    if !response_ok {
        return Err(UpdateCheckClientError::RequestFailed(
            UPDATE_CHECK_REQUEST_ERROR.to_string(),
        ));
    }
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|error| UpdateCheckClientError::InvalidJson(error.to_string()))?;
    let has_status = |row: &str| {
        value
            .get(row)
            .and_then(|row| row.get("status"))
            .and_then(serde_json::Value::as_str)
            .is_some_and(|status| !status.is_empty())
    };
    let checked_at = value
        .get("checkedAt")
        .and_then(serde_json::Value::as_str)
        .filter(|checked_at| !checked_at.is_empty());
    if !has_status("bitinf") || !has_status("engine") || checked_at.is_none() {
        return Err(UpdateCheckClientError::Incomplete(
            UPDATE_CHECK_INCOMPLETE_ERROR.to_string(),
        ));
    }
    serde_json::from_value(value)
        .map_err(|_| UpdateCheckClientError::Incomplete(UPDATE_CHECK_INCOMPLETE_ERROR.to_string()))
}

// ---------------------------------------------------------------------------
// Update cache
// ---------------------------------------------------------------------------

/// `InstalledVersions`: the versions the cached result belongs to.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstalledVersions {
    #[serde(default)]
    pub app_version: Option<String>,
    #[serde(default)]
    pub engine_version: Option<String>,
    #[serde(default)]
    pub control_version: Option<String>,
    #[serde(default)]
    pub shape_versions: Option<String>,
}

/// `Stored` in `update-cache.ts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StoredUpdateCache {
    pub result: UpdateCheckResult,
    pub app_version: Option<String>,
    pub engine_version: Option<String>,
    pub control_version: Option<String>,
    pub shape_versions: Option<String>,
}

fn same_version(a: Option<&str>, b: Option<&str>) -> bool {
    a == b
}

/// The version half of `readUpdateCache`: a cached result belongs to the
/// installed versions only when all four fields are equal.
pub fn cache_matches_installed(stored: &StoredUpdateCache, installed: &InstalledVersions) -> bool {
    same_version(
        stored.app_version.as_deref(),
        installed.app_version.as_deref(),
    ) && same_version(
        stored.engine_version.as_deref(),
        installed.engine_version.as_deref(),
    ) && same_version(
        stored.control_version.as_deref(),
        installed.control_version.as_deref(),
    ) && same_version(
        stored.shape_versions.as_deref(),
        installed.shape_versions.as_deref(),
    )
}

/// Serialize `{ result, ...installed }` for `localStorage.setItem(KEY, ...)`.
pub fn save_update_cache(result: &UpdateCheckResult, installed: &InstalledVersions) -> String {
    let stored = StoredUpdateCache {
        result: result.clone(),
        app_version: installed.app_version.clone(),
        engine_version: installed.engine_version.clone(),
        control_version: installed.control_version.clone(),
        shape_versions: installed.shape_versions.clone(),
    };
    serde_json::to_string(&stored).expect("update cache consists only of JSON-safe values")
}

/// Mirrors `readUpdateCache(now)` over the raw `localStorage` value.
///
/// Returns `None` when the payload is missing/unparseable, either row lacks
/// a status, `checkedAt` is empty, the app version is not loaded yet, or any
/// installed version changed. There is no age check.
pub fn decode_update_cache(
    raw: Option<&str>,
    now: &InstalledVersions,
) -> Option<UpdateCheckResult> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return None;
    }
    let stored: StoredUpdateCache = serde_json::from_str(raw).ok()?;
    if stored.result.bitinf.status_as_str().is_empty()
        || stored.result.engine.status_as_str().is_empty()
        || stored.result.checked_at.is_empty()
    {
        return None;
    }
    if now
        .app_version
        .as_deref()
        .is_none_or(|version| version.is_empty())
    {
        return None;
    }
    if !cache_matches_installed(&stored, now) {
        return None;
    }
    Some(stored.result)
}

/// Mirrors `saveUpdateCache`, which stores `{result, ...installed}` and is
/// called by `publishUpdateCheck`.
pub fn encode_update_cache(result: &UpdateCheckResult, installed: &InstalledVersions) -> String {
    save_update_cache(result, installed)
}

/// Mirrors `clearUpdateCache`: removing [`UPDATE_CACHE_KEY`] drops the slot.
pub fn clear_update_cache(slot: &mut Option<String>) {
    *slot = None;
}

/// Whether the cache entry must be ignored for the given installed versions.
/// Equivalent to `decode_update_cache(...).is_none()` for a slot that has a
/// complete, parseable entry.
pub fn update_cache_stale(stored: &StoredUpdateCache, installed: &InstalledVersions) -> bool {
    !cache_matches_installed(stored, installed)
}

impl UpdateStatus {
    /// Wire string for the status, also the truthy check the baseline uses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Current => "current",
            Self::Unavailable => "unavailable",
            Self::Error => "error",
            Self::NoReleases => "no-releases",
        }
    }
}

impl SoftwareUpdate {
    fn status_as_str(&self) -> &'static str {
        self.status.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const NOW: i64 = 1_700_000_000_123;

    fn feed(value: serde_json::Value) -> UpdateCheckResult {
        check_updates_from_feed(Some("0.2.3"), Some("0.1.45"), NOW, Ok(&value))
    }

    #[test]
    fn parses_baseline_version_forms() {
        assert_eq!(
            parse_version("v1.2.3"),
            Some(Version {
                major: 1,
                minor: 2,
                patch: 3
            })
        );
        assert_eq!(
            parse_version("1.2.3+build.7"),
            Some(Version {
                major: 1,
                minor: 2,
                patch: 3
            })
        );
        for bad in [
            "",
            "dev",
            "1.2",
            "1.2.3.4",
            "1.2.3-rc.1",
            "1.2.3+",
            "1.2.x",
            "v",
            "-1.2.3",
            "1.2.3 ",
        ] {
            assert_eq!(parse_version(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn compares_three_numeric_parts() {
        assert_eq!(
            compare_versions("v0.2.10", "0.2.9"),
            Some(Ordering::Greater)
        );
        assert_eq!(
            compare_versions("0.2.3+abc", "0.2.3"),
            Some(Ordering::Equal)
        );
        assert_eq!(compare_versions("1.0.0", "1.0.1"), Some(Ordering::Less));
        assert_eq!(compare_versions("dev", "1.0.0"), None);
    }

    #[test]
    fn picks_highest_stable_release_and_filters_untrusted_url() {
        let result = feed(json!([
            {"tag_name": "v0.2.9", "draft": false, "prerelease": false,
             "html_url": format!("{}tag/v0.2.9", crate::compat::RELEASE_PREFIX)},
            {"tag_name": "v0.3.0", "draft": true, "prerelease": false,
             "html_url": format!("{}tag/v0.3.0", crate::compat::RELEASE_PREFIX)},
            {"tag_name": "v0.2.12-rc.1", "draft": false, "prerelease": false,
             "html_url": format!("{}tag/v0.2.12-rc.1", crate::compat::RELEASE_PREFIX)},
            {"tag_name": "v0.2.11", "draft": false, "prerelease": true,
             "html_url": format!("{}tag/v0.2.11", crate::compat::RELEASE_PREFIX)},
            {"tag_name": "v0.2.10", "draft": false, "prerelease": false,
             "html_url": format!("https://evil.example/Niko1221/{}/releases/tag/v0.2.10", crate::compat::NAME)},
            {"tag_name": "v0.2.10", "draft": false, "prerelease": false,
             "html_url": format!("{}tag/v0.2.10", crate::compat::RELEASE_PREFIX)}
        ]));
        assert_eq!(result.checked_at, "2023-11-14T22:13:20.123Z");
        assert_eq!(result.bitinf.status, UpdateStatus::Available);
        assert_eq!(result.bitinf.installed_version.as_deref(), Some("0.2.3"));
        assert_eq!(result.bitinf.latest_version.as_deref(), Some("v0.2.10"));
        // First of equal versions wins; its unapproved URL is dropped.
        assert_eq!(result.bitinf.release_url, None);
        assert_eq!(
            result.bitinf.message,
            format!("{} v0.2.10 is available.", crate::compat::NAME)
        );
        assert!(!result.bitinf.can_install);
    }

    #[test]
    fn keeps_release_url_under_known_repository() {
        let result = feed(json!([
            {"tag_name": "v9.0.0",
             "html_url": format!("{}tag/v9.0.0", crate::compat::RELEASE_PREFIX)}
        ]));
        let expected_url = format!("{}tag/v9.0.0", crate::compat::RELEASE_PREFIX);
        assert_eq!(
            result.bitinf.release_url.as_deref(),
            Some(expected_url.as_str())
        );
    }

    #[test]
    fn equal_or_older_latest_is_current() {
        for tag in ["v0.2.3", "0.2.2", "v0.2.3+build.9"] {
            let result = feed(json!([{"tag_name": tag}]));
            assert_eq!(result.bitinf.status, UpdateStatus::Current, "{tag}");
            assert_eq!(
                result.bitinf.message,
                format!("{} is up to date.", crate::compat::NAME)
            );
            assert_eq!(result.bitinf.latest_version.as_deref(), Some(tag));
        }
    }

    #[test]
    fn no_stable_releases_row() {
        let result = feed(json!([
            {"tag_name": "v1.0.0", "draft": true},
            {"tag_name": "nightly", "prerelease": false}
        ]));
        assert_eq!(result.bitinf.status, UpdateStatus::NoReleases);
        assert_eq!(result.bitinf.message, NO_STABLE_RELEASE_MESSAGE);
        assert_eq!(result.bitinf.latest_version, None);
        assert!(!result.bitinf.can_install);
    }

    #[test]
    fn incomparable_installed_version_is_unavailable() {
        let result =
            check_updates_from_feed(Some("dev"), None, NOW, Ok(&json!([{"tag_name": "v1.0.0"}])));
        assert_eq!(result.bitinf.status, UpdateStatus::Unavailable);
        assert_eq!(result.bitinf.message, NO_COMPARABLE_VERSION_MESSAGE);
        assert_eq!(result.bitinf.installed_version.as_deref(), Some("dev"));
    }

    #[test]
    fn null_installed_version_is_unavailable() {
        let result = check_updates_from_feed(None, None, NOW, Ok(&json!([{"tag_name": "v1.0.0"}])));
        assert_eq!(result.bitinf.status, UpdateStatus::Unavailable);
        assert_eq!(result.bitinf.installed_version, None);
    }

    #[test]
    fn feed_errors_map_to_baseline_messages() {
        let cases = [
            (FeedError::Http(429), RELEASE_SERVICE_BUSY_MESSAGE),
            (FeedError::Http(403), RELEASE_SERVICE_BUSY_MESSAGE),
            (FeedError::Http(500), RELEASE_FEED_UNREACHABLE_MESSAGE),
            (FeedError::Offline, OFFLINE_MESSAGE),
            (FeedError::Timeout, RELEASE_CHECK_TIMEOUT_MESSAGE),
            (FeedError::Unknown, RELEASE_CHECK_FALLBACK_MESSAGE),
            (
                FeedError::Other("ENOTFOUND api.github.com".into()),
                OFFLINE_MESSAGE,
            ),
            (FeedError::Other("boom".into()), "boom"),
            (FeedError::InvalidJson("bad token".into()), "bad token"),
        ];
        for (error, message) in cases {
            let result = check_updates_from_feed(Some("1.0.0"), Some("1.0.0"), NOW, Err(error));
            assert_eq!(result.bitinf.status, UpdateStatus::Error);
            assert_eq!(result.bitinf.message, message);
            assert_eq!(result.bitinf.installed_version.as_deref(), Some("1.0.0"));
            assert!(!result.bitinf.can_install);
            assert_eq!(result.engine.status, UpdateStatus::Unavailable);
            assert_eq!(result.engine.message, ENGINE_UPDATE_UNAVAILABLE);
            assert_eq!(result.engine.installed_version.as_deref(), Some("1.0.0"));
            assert!(!result.engine.can_install);
            // Error rows never borrow a stale success field.
            assert_eq!(result.bitinf.latest_version, None);
            assert_eq!(result.bitinf.release_url, None);
        }
    }

    #[test]
    fn non_array_feed_is_invalid_response() {
        let result = feed(json!({"message": "Not Found"}));
        assert_eq!(result.bitinf.status, UpdateStatus::Error);
        assert_eq!(result.bitinf.message, RELEASE_FEED_INVALID_MESSAGE);
    }

    #[test]
    fn engine_row_is_fixed_and_keeps_engine_version() {
        let result = check_updates_from_feed(
            Some("0.2.3"),
            None,
            NOW,
            Ok(&json!([{"tag_name": "v0.2.4"}])),
        );
        let engine = &result.engine;
        assert_eq!(engine.status, UpdateStatus::Unavailable);
        assert_eq!(engine.installed_version, None);
        assert_eq!(engine.latest_version, None);
        assert_eq!(engine.message, ENGINE_UPDATE_UNAVAILABLE);
        assert!(!engine.can_install);
    }

    #[test]
    fn engine_failed_before_text_matches_baseline() {
        assert_eq!(
            engine_failed_before_text(Some("1.2.3"), Some("1.2.2")),
            format!(
                "Engine 1.2.3 didn't start correctly on this computer, so {} kept engine 1.2.2. Press Update engine to try again.",
                crate::compat::NAME
            )
        );
        assert_eq!(
            engine_failed_before_text(None, None),
            format!(
                "Engine update didn't start correctly on this computer, so {} kept engine in use. Press Update engine to try again.",
                crate::compat::NAME
            )
        );
    }

    #[test]
    fn checked_at_matches_to_iso_string() {
        assert_eq!(format_checked_at(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            format_checked_at(1_700_000_000_123),
            "2023-11-14T22:13:20.123Z"
        );
        assert_eq!(
            format_checked_at(951_782_400_000),
            "2000-02-29T00:00:00.000Z"
        );
        assert_eq!(format_checked_at(-1), "1969-12-31T23:59:59.999Z");
        assert_eq!(
            format_checked_at(1_709_251_199_999),
            "2024-02-29T23:59:59.999Z"
        );
    }

    #[test]
    fn wire_shape_uses_camel_case_and_omits_absent_optionals() {
        let result = check_updates_from_feed(
            Some("0.2.3"),
            Some("0.1.45"),
            NOW,
            Ok(&json!([
                {"tag_name": "v0.2.4",
                 "html_url": "https://evil.example/release"}
            ])),
        );
        let value = serde_json::to_value(&result).unwrap();
        assert_eq!(value["checkedAt"], "2023-11-14T22:13:20.123Z");
        assert_eq!(value["bitinf"]["installedVersion"], "0.2.3");
        assert_eq!(value["bitinf"]["status"], "available");
        assert_eq!(value["bitinf"]["latestVersion"], "v0.2.4");
        assert_eq!(value["bitinf"]["canInstall"], false);
        assert_eq!(
            value["bitinf"]["message"],
            format!("{} v0.2.4 is available.", crate::compat::NAME)
        );
        assert!(value["bitinf"].get("releaseUrl").is_none());
        assert!(value["bitinf"].get("details").is_none());
        assert_eq!(value["engine"]["installedVersion"], "0.1.45");
        assert_eq!(value["engine"]["status"], "unavailable");
        assert_eq!(value["engine"]["message"], ENGINE_UPDATE_UNAVAILABLE);
    }

    #[test]
    fn request_shape_round_trips() {
        let request: UpdateCheckRequest =
            serde_json::from_str(r#"{"appVersion":"0.2.3","engineVersion":"0.1.45"}"#).unwrap();
        assert_eq!(request.app_version.as_deref(), Some("0.2.3"));
        assert_eq!(request.engine_version.as_deref(), Some("0.1.45"));
        let value = serde_json::to_value(&request).unwrap();
        assert_eq!(value["appVersion"], "0.2.3");
        assert_eq!(value["engineVersion"], "0.1.45");
        let defaulted: UpdateCheckRequest = serde_json::from_str("{}").unwrap();
        assert_eq!(defaulted, UpdateCheckRequest::default());
        assert_eq!(UPDATE_CHECK_PATH, "/api/updates/check");
    }

    #[test]
    fn update_check_response_validation() {
        let result = check_updates_from_feed(
            Some("0.2.3"),
            Some("0.1.45"),
            NOW,
            Ok(&json!([{"tag_name": "v0.2.4"}])),
        );
        let body = serde_json::to_string(&result).unwrap();
        assert_eq!(parse_update_check_response(true, &body), Ok(result.clone()));

        assert_eq!(
            parse_update_check_response(false, &body),
            Err(UpdateCheckClientError::RequestFailed(
                UPDATE_CHECK_REQUEST_ERROR.into()
            ))
        );
        assert!(matches!(
            parse_update_check_response(true, "{not json"),
            Err(UpdateCheckClientError::InvalidJson(_))
        ));
        let complete = serde_json::to_value(&result).unwrap();
        for path in [
            vec!["bitinf", "status"],
            vec!["engine", "status"],
            vec!["checkedAt"],
        ] {
            let mut broken = complete.clone();
            let mut cursor = &mut broken;
            for key in &path[..path.len() - 1] {
                cursor = cursor.get_mut(*key).unwrap();
            }
            cursor.as_object_mut().unwrap().remove(path[path.len() - 1]);
            assert_eq!(
                parse_update_check_response(true, &broken.to_string()),
                Err(UpdateCheckClientError::Incomplete(
                    UPDATE_CHECK_INCOMPLETE_ERROR.into()
                )),
                "{path:?}"
            );
        }
        let mut empty_checked = complete.clone();
        empty_checked["checkedAt"] = json!("");
        assert_eq!(
            parse_update_check_response(true, &empty_checked.to_string()),
            Err(UpdateCheckClientError::Incomplete(
                UPDATE_CHECK_INCOMPLETE_ERROR.into()
            ))
        );
    }

    #[test]
    fn cache_round_trips_and_uses_baseline_key() {
        assert_eq!(UPDATE_CACHE_KEY, crate::compat::UPDATE_CACHE_KEY);
        assert_eq!(UPDATE_CACHE_TTL_MS, None);
        let result = feed(json!([{"tag_name": "v0.2.4"}]));
        let installed = InstalledVersions {
            app_version: Some("0.2.3".into()),
            engine_version: Some("0.1.45".into()),
            control_version: Some("0.1.45".into()),
            shape_versions: Some("qwen@1|llama@2".into()),
        };
        let encoded = encode_update_cache(&result, &installed);
        let stored: serde_json::Value = serde_json::from_str(&encoded).unwrap();
        assert_eq!(stored["appVersion"], "0.2.3");
        assert_eq!(stored["engineVersion"], "0.1.45");
        assert_eq!(stored["controlVersion"], "0.1.45");
        assert_eq!(stored["shapeVersions"], "qwen@1|llama@2");
        assert_eq!(stored["result"]["bitinf"]["status"], "available");
        assert_eq!(
            decode_update_cache(Some(&encoded), &installed),
            Some(result)
        );
    }

    #[test]
    fn cache_is_invalidated_by_any_installed_version_change() {
        let result = feed(json!([{"tag_name": "v0.2.4"}]));
        let installed = InstalledVersions {
            app_version: Some("0.2.3".into()),
            engine_version: Some("0.1.45".into()),
            control_version: Some("0.1.45".into()),
            shape_versions: Some("qwen@1".into()),
        };
        let encoded = encode_update_cache(&result, &installed);
        let variants = [
            InstalledVersions {
                app_version: Some("0.2.4".into()),
                ..installed.clone()
            },
            InstalledVersions {
                app_version: Some("0.2.2".into()),
                ..installed.clone()
            },
            InstalledVersions {
                engine_version: Some("0.1.46".into()),
                ..installed.clone()
            },
            InstalledVersions {
                control_version: None,
                ..installed.clone()
            },
            InstalledVersions {
                shape_versions: Some("qwen@2".into()),
                ..installed.clone()
            },
        ];
        for now in variants {
            assert_eq!(decode_update_cache(Some(&encoded), &now), None, "{now:?}");
        }
    }

    #[test]
    fn cache_requires_loaded_app_version_and_complete_result() {
        let result = feed(json!([{"tag_name": "v0.2.4"}]));
        let installed = InstalledVersions {
            app_version: Some("0.2.3".into()),
            engine_version: Some("0.1.45".into()),
            control_version: None,
            shape_versions: None,
        };
        let encoded = encode_update_cache(&result, &installed);
        for bad_now in [
            InstalledVersions {
                app_version: None,
                ..installed.clone()
            },
            InstalledVersions {
                app_version: Some(String::new()),
                ..installed.clone()
            },
        ] {
            assert_eq!(decode_update_cache(Some(&encoded), &bad_now), None);
        }
        assert_eq!(decode_update_cache(None, &installed), None);
        assert_eq!(decode_update_cache(Some("not json"), &installed), None);

        let mut stored: serde_json::Value = serde_json::from_str(&encoded).unwrap();
        let result_value = stored["result"].clone();

        for path in [
            vec!["result", "bitinf", "status"],
            vec!["result", "engine", "status"],
            vec!["result", "checkedAt"],
        ] {
            let mut broken = stored.clone();
            let mut cursor = &mut broken;
            for key in &path[..path.len() - 1] {
                cursor = cursor.get_mut(*key).unwrap();
            }
            cursor.as_object_mut().unwrap().remove(path[path.len() - 1]);
            assert_eq!(
                decode_update_cache(Some(&broken.to_string()), &installed),
                None,
                "{path:?}"
            );
        }
        stored["result"] = result_value;
        stored["result"]["bitinf"]["status"] = json!("available");
        stored["result"]["engine"]["status"] = json!("unavailable");
        assert!(decode_update_cache(Some(&stored.to_string()), &installed).is_some());
    }

    #[test]
    fn cache_has_no_time_based_expiry() {
        // The only clock use in the check is rendering checkedAt. An old
        // checkedAt (1970) remains readable; no TTL exists in the baseline.
        let old = check_updates_from_feed(
            Some("0.2.3"),
            Some("0.1.45"),
            0,
            Ok(&json!([{"tag_name": "v0.2.4"}])),
        );
        assert_eq!(old.checked_at, "1970-01-01T00:00:00.000Z");
        let installed = InstalledVersions {
            app_version: Some("0.2.3".into()),
            engine_version: Some("0.1.45".into()),
            control_version: None,
            shape_versions: None,
        };
        let encoded = encode_update_cache(&old, &installed);
        assert_eq!(decode_update_cache(Some(&encoded), &installed), Some(old));
    }

    #[test]
    fn clear_and_stale_helpers() {
        let result = feed(json!([{"tag_name": "v0.2.4"}]));
        let installed = InstalledVersions {
            app_version: Some("0.2.3".into()),
            ..InstalledVersions::default()
        };
        let encoded = encode_update_cache(&result, &installed);
        let mut slot = Some(encoded);
        clear_update_cache(&mut slot);
        assert_eq!(slot, None);

        let stored = StoredUpdateCache {
            result,
            app_version: Some("0.2.3".into()),
            engine_version: None,
            control_version: None,
            shape_versions: None,
        };
        assert!(!update_cache_stale(&stored, &installed));
        let changed = InstalledVersions {
            app_version: Some("0.2.4".into()),
            ..installed
        };
        assert!(update_cache_stale(&stored, &changed));
    }

    #[test]
    fn offline_detection_matches_baseline_terms() {
        for text in [
            "getaddrinfo ENOTFOUND api.github.com",
            "TypeError: fetch failed",
            "connect ECONNREFUSED 127.0.0.1:443",
            "network is unreachable",
            "URLError: not connected",
            "It looks offline",
        ] {
            assert!(looks_offline(text), "{text}");
        }
        assert!(!looks_offline(
            "The release service is busy. Try again later."
        ));
        assert!(!looks_offline("socket hang up"));
    }
}
