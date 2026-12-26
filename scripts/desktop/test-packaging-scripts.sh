#!/usr/bin/env bash
# Structural smoke test for the cross-platform desktop packaging scripts.
# Does not need NSIS, appimagetool, dpkg-deb or a display.
set -euo pipefail
LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="${BITINF_DESKTOP_BIN:-$ROOT/target/debug/bitinf-desktop}"

if [[ ! -x "$BIN" ]]; then
  (cd "$ROOT" && cargo build -p bitinf-desktop --offline)
fi
if [[ ! -x "$BIN" ]]; then
  echo "test-packaging-scripts.sh: binary not found: $BIN" >&2
  exit 1
fi

VERSION="$("$BIN" --version | awk '{print $NF}')"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/bitinf-packaging-scripts.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

FAKE_BITINF="$TMP/bitinf"
printf '#!/bin/sh\nexit 0\n' > "$FAKE_BITINF"
chmod 755 "$FAKE_BITINF"

# 1. Shell syntax + Python generator syntax.
for script in \
  generate-icons.py \
  package-macos.sh \
  test-package-macos.sh \
  smoke-macos.sh \
  install-linux.sh \
  package-linux.sh \
  package-debian.sh \
  test-packaging-scripts.sh
do
  if [[ "$script" == *.py ]]; then
    python3 -c 'import sys; compile(open(sys.argv[1]).read(), sys.argv[1], "exec")' \
      "$ROOT/scripts/desktop/$script"
  else
    bash -n "$ROOT/scripts/desktop/$script"
  fi
done
grep -q -- '--bitinf-bin' "$ROOT/scripts/desktop/package-macos.sh"

# 2. Linux install script (DESTDIR staging).
DEST="$TMP/install-root"
"$ROOT/scripts/desktop/install-linux.sh" \
  --binary "$BIN" --bitinf-bin "$FAKE_BITINF" --prefix /usr --destdir "$DEST" >/dev/null
for file in \
  usr/bin/bitinf-desktop \
  usr/bin/bitinf \
  usr/share/applications/bitinf-desktop.desktop \
  usr/share/icons/hicolor/32x32/apps/bitinf-desktop.png \
  usr/share/icons/hicolor/512x512/apps/bitinf-desktop.png \
  usr/share/doc/bitinf-desktop/README.md
do
  [[ -f "$DEST/$file" ]] || { echo "install-linux.sh missing $file" >&2; exit 1; }
done
[[ -x "$DEST/usr/bin/bitinf-desktop" ]] || { echo "installed desktop binary not executable" >&2; exit 1; }
[[ -x "$DEST/usr/bin/bitinf" ]] || { echo "installed bitinf helper not executable" >&2; exit 1; }
[[ "$(grep '^Exec=' "$DEST/usr/share/applications/bitinf-desktop.desktop")" == 'Exec="/usr/bin/bitinf-desktop"' ]]
grep -qx 'Name=BitInf' "$DEST/usr/share/applications/bitinf-desktop.desktop"
grep -qx 'Icon=bitinf-desktop' "$DEST/usr/share/applications/bitinf-desktop.desktop"

# 3. AppImage-style AppDir launcher.
"$ROOT/scripts/desktop/package-linux.sh" \
  --binary "$BIN" --bitinf-bin "$FAKE_BITINF" --output "$TMP/linux" >/dev/null
APPDIR="$TMP/linux/BitInf.AppDir"
for file in \
  AppRun \
  bitinf-desktop.desktop \
  bitinf-desktop.png \
  usr/bin/bitinf-desktop \
  usr/bin/bitinf \
  usr/share/applications/bitinf-desktop.desktop \
  usr/share/icons/hicolor/32x32/apps/bitinf-desktop.png \
  usr/share/icons/hicolor/128x128/apps/bitinf-desktop.png \
  usr/share/icons/hicolor/256x256/apps/bitinf-desktop.png \
  usr/share/icons/hicolor/512x512/apps/bitinf-desktop.png
do
  [[ -f "$APPDIR/$file" ]] || { echo "package-linux.sh missing $file" >&2; exit 1; }
done
[[ -x "$APPDIR/AppRun" ]] || { echo "AppRun is not executable" >&2; exit 1; }
grep -q 'usr/bin/bitinf-desktop' "$APPDIR/AppRun"
grep -qx 'Exec=bitinf-desktop' "$APPDIR/bitinf-desktop.desktop"
grep -qx 'Icon=bitinf-desktop' "$APPDIR/bitinf-desktop.desktop"

# 4. Debian package staging metadata + files.
"$ROOT/scripts/desktop/package-debian.sh" \
  --binary "$BIN" --bitinf-bin "$FAKE_BITINF" --arch arm64 \
  --output "$TMP/deb" --stage-only >/dev/null
STAGE="$TMP/deb/bitinf-desktop_${VERSION}_arm64"
CONTROL="$STAGE/DEBIAN/control"
[[ -f "$CONTROL" ]] || { echo "missing $CONTROL" >&2; exit 1; }
for field in Package Version Architecture Depends Installed-Size Description; do
  grep -q "^${field}:" "$CONTROL" || { echo "control lacks $field" >&2; exit 1; }
done
grep -qx 'Package: bitinf-desktop' "$CONTROL"
grep -qx "Version: $VERSION" "$CONTROL"
grep -qx 'Architecture: arm64' "$CONTROL"
grep -q '^Depends:.*libwebkit2gtk-4.1-0' "$CONTROL"
[[ -x "$STAGE/DEBIAN/postinst" ]] || { echo "postinst not executable" >&2; exit 1; }
[[ -f "$STAGE/usr/share/doc/bitinf-desktop/copyright" ]] || { echo "missing Debian copyright" >&2; exit 1; }
[[ -x "$STAGE/usr/bin/bitinf-desktop" && -x "$STAGE/usr/bin/bitinf" ]]
grep -q '@VERSION@' "$ROOT/scripts/desktop/debian/control.in"

# 5. Windows installer script/manifest structure.
NSI="$ROOT/scripts/desktop/windows/bitinf-desktop.nsi"
WINDOWS_README="$ROOT/scripts/desktop/windows/README.md"
MANIFEST="$ROOT/scripts/desktop/windows/bitinf-desktop.exe.manifest"
for file in "$NSI" "$WINDOWS_README" "$MANIFEST"; do
  [[ -f "$file" ]] || { echo "missing Windows packaging file: $file" >&2; exit 1; }
done
grep -q '^OutFile ' "$NSI"
grep -q '^InstallDir ' "$NSI"
grep -q '^Section "BitInf Desktop"' "$NSI"
grep -q '^Section "Uninstall"' "$NSI"
grep -q 'BITINF_ENGINE' "$NSI"
grep -q 'bitinf.exe' "$NSI"
grep -q 'WEBVIEW2_LOADER' "$NSI"
grep -q 'WebView2Loader.dll' "$NSI"
grep -q 'DisplayVersion' "$NSI"
grep -q 'VIProductVersion' "$NSI"
grep -q 'APP_VERSION_QUAD' "$NSI"
grep -q 'dpiAware' "$MANIFEST"
grep -q 'supportedOS' "$MANIFEST"
grep -q 'WebView2' "$WINDOWS_README"

echo "packaging scripts test: ok (BitInf $VERSION)"
