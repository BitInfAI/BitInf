#!/usr/bin/env bash
# Build an AppImage-style BitInf.AppDir (AppRun + usr/bin + desktop entry + icons).
# A real AppImage still needs appimagetool/mksquashfs; this script produces the
# portable AppDir layout those tools consume.
set -euo pipefail
LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/desktop/package-linux.sh [OPTIONS]

Options:
  --binary PATH      bitinf-desktop executable to package
  --bitinf-bin PATH  optional `bitinf` executable installed as usr/bin/bitinf
                     (needed for --model/--tokenizer spawn mode when the user
                     does not provide --server-bin/BITINF_BIN/PATH)
  --output DIR       directory that receives BitInf.AppDir (default: <repo>/dist)
  -h, --help         show this help

Layout:
  BitInf.AppDir/AppRun
  BitInf.AppDir/bitinf-desktop.desktop
  BitInf.AppDir/bitinf-desktop.png
  BitInf.AppDir/usr/bin/bitinf-desktop
  BitInf.AppDir/usr/bin/bitinf          (only with --bitinf-bin)
  BitInf.AppDir/usr/share/applications/bitinf-desktop.desktop
  BitInf.AppDir/usr/share/icons/hicolor/.../apps/bitinf-desktop.png
EOF
}

BINARY=""
BITINF_BIN=""
OUTPUT="$ROOT/dist"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary)
      [[ $# -ge 2 ]] || { echo "package-linux.sh: --binary needs a path" >&2; exit 2; }
      BINARY="$2"
      shift 2
      ;;
    --bitinf-bin)
      [[ $# -ge 2 ]] || { echo "package-linux.sh: --bitinf-bin needs a path" >&2; exit 2; }
      BITINF_BIN="$2"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || { echo "package-linux.sh: --output needs a directory" >&2; exit 2; }
      OUTPUT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "package-linux.sh: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$BINARY" ]]; then
  BINARY="$ROOT/target/release/bitinf-desktop"
  if [[ ! -x "$BINARY" ]]; then
    echo "Building release bitinf-desktop..."
    (cd "$ROOT" && cargo build -p bitinf-desktop --release --locked)
  fi
fi
if [[ ! -x "$BINARY" ]]; then
  echo "package-linux.sh: executable not found or not executable: $BINARY" >&2
  exit 1
fi

VERSION_OUTPUT="$("$BINARY" --version)"
VERSION="${VERSION_OUTPUT##* }"
if [[ ! "$VERSION" =~ ^[0-9A-Za-z._+-]+$ ]]; then
  echo "package-linux.sh: could not parse version from: $VERSION_OUTPUT" >&2
  exit 1
fi

APPDIR="$OUTPUT/BitInf.AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR"

INSTALL_ARGS=(--binary "$BINARY" --prefix /usr --destdir "$APPDIR")
if [[ -n "$BITINF_BIN" ]]; then
  INSTALL_ARGS+=(--bitinf-bin "$BITINF_BIN")
fi
"$ROOT/scripts/desktop/install-linux.sh" "${INSTALL_ARGS[@]}" >/dev/null

# AppImage's integration uses the desktop entry at the AppDir root with a bare
# Exec name and a root-level icon; keep the usr/share copy consistent too.
cp "$ROOT/scripts/desktop/bitinf-desktop.desktop" "$APPDIR/bitinf-desktop.desktop"
cp "$ROOT/scripts/desktop/bitinf-desktop.desktop" \
  "$APPDIR/usr/share/applications/bitinf-desktop.desktop"
cp "$ROOT/crates/bitinf-desktop/assets/icons/icon_512x512.png" \
  "$APPDIR/bitinf-desktop.png"
chmod 644 "$APPDIR/bitinf-desktop.desktop" "$APPDIR/bitinf-desktop.png" \
  "$APPDIR/usr/share/applications/bitinf-desktop.desktop"

cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "$HERE/usr/bin/bitinf-desktop" "$@"
EOF
chmod 755 "$APPDIR/AppRun"

for file in \
  AppRun \
  bitinf-desktop.desktop \
  bitinf-desktop.png \
  usr/bin/bitinf-desktop \
  usr/share/applications/bitinf-desktop.desktop \
  usr/share/icons/hicolor/512x512/apps/bitinf-desktop.png
do
  [[ -f "$APPDIR/$file" ]] || { echo "package-linux.sh: missing $APPDIR/$file" >&2; exit 1; }
done

echo "Packaged $APPDIR (BitInf $VERSION)"
if [[ -n "$BITINF_BIN" ]]; then
  echo "  includes engine launcher: $APPDIR/usr/bin/bitinf"
else
  echo "  --model mode needs a separate bitinf binary (or rebuild with --bitinf-bin)"
fi
