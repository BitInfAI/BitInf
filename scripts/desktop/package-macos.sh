#!/usr/bin/env bash
# Build a minimal macOS BitInf.app bundle around the bitinf-desktop binary.
# The Info.plist is rendered by the binary itself (--print-info-plist), so the
# bundle version always matches the crate version.
set -euo pipefail
LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/desktop/package-macos.sh [OPTIONS]

Options:
  --binary PATH     bitinf-desktop executable to bundle
                    (default: target/release/bitinf-desktop, built if missing)
  --bitinf-bin PATH optional `bitinf` executable copied next to the desktop
                    binary for --model/--tokenizer spawn mode
  --output DIR      directory that receives BitInf.app (default: <repo>/dist)
  --sign IDENTITY   codesign identity (default: "-", ad-hoc)
  --no-sign         skip codesign
  -h, --help        show this help

The bundle layout is:
  BitInf.app/Contents/MacOS/bitinf-desktop
  BitInf.app/Contents/MacOS/bitinf        (only with --bitinf-bin)
  BitInf.app/Contents/Info.plist
  BitInf.app/Contents/PkgInfo
  BitInf.app/Contents/Resources/AppIcon.icns
EOF
}

BINARY=""
BITINF_BIN=""
OUTPUT="$ROOT/dist"
SIGN="-"
DO_SIGN=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary)
      [[ $# -ge 2 ]] || { echo "package-macos.sh: --binary needs a path" >&2; exit 2; }
      BINARY="$2"
      shift 2
      ;;
    --bitinf-bin)
      [[ $# -ge 2 ]] || { echo "package-macos.sh: --bitinf-bin needs a path" >&2; exit 2; }
      BITINF_BIN="$2"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || { echo "package-macos.sh: --output needs a directory" >&2; exit 2; }
      OUTPUT="$2"
      shift 2
      ;;
    --sign)
      [[ $# -ge 2 ]] || { echo "package-macos.sh: --sign needs an identity" >&2; exit 2; }
      SIGN="$2"
      shift 2
      ;;
    --no-sign)
      DO_SIGN=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "package-macos.sh: unknown argument: $1" >&2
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
  echo "package-macos.sh: executable not found or not executable: $BINARY" >&2
  exit 1
fi
if [[ -n "$BITINF_BIN" && ! -x "$BITINF_BIN" ]]; then
  echo "package-macos.sh: --bitinf-bin not found or not executable: $BITINF_BIN" >&2
  exit 1
fi

VERSION_OUTPUT="$("$BINARY" --version)"
VERSION="${VERSION_OUTPUT##* }"
if [[ ! "$VERSION" =~ ^[0-9A-Za-z._+-]+$ ]]; then
  echo "package-macos.sh: could not parse version from: $VERSION_OUTPUT" >&2
  exit 1
fi

PLIST="$("$BINARY" --print-info-plist)"
if [[ -z "$PLIST" ]]; then
  echo "package-macos.sh: binary did not render an Info.plist" >&2
  exit 1
fi

ICON="$ROOT/crates/bitinf-desktop/assets/icons/AppIcon.icns"
if [[ ! -f "$ICON" ]]; then
  echo "package-macos.sh: missing icon $ICON (run scripts/desktop/generate-icons.py)" >&2
  exit 1
fi

APP="$OUTPUT/BitInf.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

cp "$BINARY" "$APP/Contents/MacOS/bitinf-desktop"
chmod 755 "$APP/Contents/MacOS/bitinf-desktop"
if [[ -n "$BITINF_BIN" ]]; then
  cp "$BITINF_BIN" "$APP/Contents/MacOS/bitinf"
  chmod 755 "$APP/Contents/MacOS/bitinf"
fi
printf '%s\n' "$PLIST" > "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"
cp "$ICON" "$APP/Contents/Resources/AppIcon.icns"

if command -v plutil >/dev/null 2>&1; then
  plutil -lint "$APP/Contents/Info.plist"
fi

if [[ "$DO_SIGN" -eq 1 ]]; then
  if command -v codesign >/dev/null 2>&1; then
    codesign --force --deep --sign "$SIGN" "$APP"
    codesign --verify --deep --strict --verbose=2 "$APP"
  else
    echo "package-macos.sh: warning: codesign not found; skipping signing" >&2
  fi
fi

echo "Packaged $APP (BitInf $VERSION)"
