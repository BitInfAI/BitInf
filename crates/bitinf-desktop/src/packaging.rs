//! Packaging metadata shared by the macOS bundle script and tests.
//!
//! The macOS `.app` bundle is just `Contents/MacOS/bitinf-desktop`,
//! `Contents/Info.plist` and `Contents/Resources/AppIcon.icns`; the plist is
//! rendered here so `scripts/desktop/package-macos.sh` does not duplicate the
//! version or bundle identifier.

/// Reverse-DNS bundle identifier used by the macOS app bundle.
pub const BUNDLE_IDENTIFIER: &str = "ai.bitinf.desktop";
/// User-visible application name.
pub const APP_NAME: &str = "BitInf";
/// Executable name inside `Contents/MacOS` and in the crate's bin target.
pub const EXECUTABLE_NAME: &str = "bitinf-desktop";
/// Icon resource name (without extension) inside `Contents/Resources`.
pub const ICON_FILE: &str = "AppIcon";
/// Minimum macOS version advertised in `Info.plist`.
pub const MINIMUM_MACOS_VERSION: &str = "11.0";

/// Escape the five XML/plist predefined entities.
pub fn xml_escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&apos;"),
            other => escaped.push(other),
        }
    }
    escaped
}

/// Render the macOS `Info.plist` for `version`.
pub fn info_plist(version: &str) -> String {
    let version = xml_escape(version);
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple Computer//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleDisplayName</key>
	<string>{APP_NAME}</string>
	<key>CFBundleExecutable</key>
	<string>{EXECUTABLE_NAME}</string>
	<key>CFBundleIconFile</key>
	<string>{ICON_FILE}</string>
	<key>CFBundleIdentifier</key>
	<string>{BUNDLE_IDENTIFIER}</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>{APP_NAME}</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleShortVersionString</key>
	<string>{version}</string>
	<key>CFBundleVersion</key>
	<string>{version}</string>
	<key>LSApplicationCategoryType</key>
	<string>public.app-category.developer-tools</string>
	<key>LSMinimumSystemVersion</key>
	<string>{MINIMUM_MACOS_VERSION}</string>
	<key>NSAppTransportSecurity</key>
	<dict>
		<key>NSAllowsLocalNetworking</key>
		<true/>
	</dict>
	<key>NSHighResolutionCapable</key>
	<true/>
	<key>NSHumanReadableCopyright</key>
	<string>MIT Licensed. BitInf contributors.</string>
	<key>NSPrincipalClass</key>
	<string>NSApplication</string>
</dict>
</plist>
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plist_contains_bundle_identity_version_and_transport_keys() {
        let plist = info_plist("0.1.0");
        assert!(plist.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(plist.ends_with("</plist>\n"));
        for needle in [
            "<key>CFBundleIdentifier</key>",
            "<string>ai.bitinf.desktop</string>",
            "<key>CFBundleExecutable</key>",
            "<string>bitinf-desktop</string>",
            "<key>CFBundleIconFile</key>",
            "<string>AppIcon</string>",
            "<key>CFBundlePackageType</key>",
            "<string>APPL</string>",
            "<key>CFBundleShortVersionString</key>",
            "<string>0.1.0</string>",
            "<key>CFBundleVersion</key>",
            "<string>0.1.0</string>",
            "<key>NSAllowsLocalNetworking</key>",
            "<key>NSHighResolutionCapable</key>",
            "<key>NSPrincipalClass</key>",
            "<string>NSApplication</string>",
        ] {
            assert!(plist.contains(needle), "missing {needle}");
        }
    }

    #[test]
    fn version_is_xml_escaped() {
        assert_eq!(
            xml_escape("a&b<c>\"d\"'e'"),
            "a&amp;b&lt;c&gt;&quot;d&quot;&apos;e&apos;"
        );
        let plist = info_plist("1.0&<beta>");
        assert!(plist.contains("<string>1.0&amp;&lt;beta&gt;</string>"));
        assert!(!plist.contains("<string>1.0&<beta></string>"));
    }

    #[test]
    fn packaging_constants_match_desktop_binary() {
        assert_eq!(APP_NAME, "BitInf");
        assert_eq!(EXECUTABLE_NAME, env!("CARGO_PKG_NAME"));
        assert_eq!(ICON_FILE, "AppIcon");
    }
}
