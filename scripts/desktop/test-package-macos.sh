#!/usr/bin/env bash
# Smoke-test scripts/desktop/package-macos.sh without opening a window.
set -euo pipefail
LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="${BITINF_DESKTOP_BIN:-$ROOT/target/debug/bitinf-desktop}"

if [[ ! -x "$BIN" ]]; then
  (cd "$ROOT" && cargo build -p bitinf-desktop --offline)
fi
if [[ ! -x "$BIN" ]]; then
  echo "test-package-macos.sh: binary not found: $BIN" >&2
  exit 1
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/bitinf-package-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

FAKE_BITINF="$TMP/bitinf"
printf '#!/bin/sh\nexit 0\n' > "$FAKE_BITINF"
chmod 755 "$FAKE_BITINF"

"$ROOT/scripts/desktop/package-macos.sh" \
  --binary "$BIN" --bitinf-bin "$FAKE_BITINF" --output "$TMP" --no-sign

APP="$TMP/BitInf.app"
for file in \
  Contents/MacOS/bitinf-desktop \
  Contents/MacOS/bitinf \
  Contents/Info.plist \
  Contents/PkgInfo \
  Contents/Resources/AppIcon.icns
do
  [[ -f "$APP/$file" ]] || { echo "missing $APP/$file" >&2; exit 1; }
done
[[ -x "$APP/Contents/MacOS/bitinf-desktop" ]] || { echo "bundled binary is not executable" >&2; exit 1; }
[[ "$(cat "$APP/Contents/PkgInfo")" == "APPL????" ]] || { echo "bad PkgInfo" >&2; exit 1; }

plutil -lint "$APP/Contents/Info.plist"
[[ "$(plutil -extract CFBundleIdentifier raw "$APP/Contents/Info.plist")" == "ai.bitinf.desktop" ]]
[[ "$(plutil -extract CFBundleExecutable raw "$APP/Contents/Info.plist")" == "bitinf-desktop" ]]
[[ "$(plutil -extract CFBundleIconFile raw "$APP/Contents/Info.plist")" == "AppIcon" ]]

VERSION="$("$BIN" --version | awk '{print $NF}')"
[[ "$(plutil -extract CFBundleShortVersionString raw "$APP/Contents/Info.plist")" == "$VERSION" ]]
[[ "$(plutil -extract CFBundleVersion raw "$APP/Contents/Info.plist")" == "$VERSION" ]]

echo "package-macos test: ok (BitInf $VERSION at $APP)"
