#!/usr/bin/env bash
# Install bitinf-desktop into a Linux prefix (or a DESTDIR staging tree).
set -euo pipefail
LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/desktop/install-linux.sh [OPTIONS]

Options:
  --binary PATH      bitinf-desktop executable
                     (default: target/release/bitinf-desktop, built if missing)
  --bitinf-bin PATH  optional `bitinf` executable installed next to the desktop
                     binary for --model/--tokenizer spawn mode
  --prefix DIR       installation prefix (default: $HOME/.local, else /usr/local)
  --destdir DIR      staging root prepended to --prefix (for .deb/AppDir builds)
  -h, --help         show this help

Installed files (below --destdir + --prefix):
  bin/bitinf-desktop
  bin/bitinf                  (only with --bitinf-bin)
  share/applications/bitinf-desktop.desktop
  share/icons/hicolor/{32x32,128x128,256x256,512x512}/apps/bitinf-desktop.png
  share/doc/bitinf-desktop/README.md
EOF
}

BINARY=""
BITINF_BIN=""
PREFIX="${HOME:-}/.local"
if [[ -z "${HOME:-}" ]]; then
  PREFIX="/usr/local"
fi
DESTDIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary)
      [[ $# -ge 2 ]] || { echo "install-linux.sh: --binary needs a path" >&2; exit 2; }
      BINARY="$2"
      shift 2
      ;;
    --bitinf-bin)
      [[ $# -ge 2 ]] || { echo "install-linux.sh: --bitinf-bin needs a path" >&2; exit 2; }
      BITINF_BIN="$2"
      shift 2
      ;;
    --prefix)
      [[ $# -ge 2 ]] || { echo "install-linux.sh: --prefix needs a directory" >&2; exit 2; }
      PREFIX="$2"
      shift 2
      ;;
    --destdir)
      [[ $# -ge 2 ]] || { echo "install-linux.sh: --destdir needs a directory" >&2; exit 2; }
      DESTDIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "install-linux.sh: unknown argument: $1" >&2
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
  echo "install-linux.sh: executable not found or not executable: $BINARY" >&2
  exit 1
fi
if [[ -n "$BITINF_BIN" && ! -x "$BITINF_BIN" ]]; then
  echo "install-linux.sh: --bitinf-bin not found or not executable: $BITINF_BIN" >&2
  exit 1
fi
if [[ "$PREFIX" != /* ]]; then
  echo "install-linux.sh: --prefix must be an absolute path: $PREFIX" >&2
  exit 1
fi

PREFIX="${PREFIX%/}"
if [[ -z "$PREFIX" ]]; then
  PREFIX="/"
fi
if [[ "$PREFIX" == "/" ]]; then
  DEST="${DESTDIR%/}"
else
  DEST="${DESTDIR%/}${PREFIX}"
fi
if [[ -z "$DEST" ]]; then
  DEST="/"
fi
DEST="${DEST%/}"

ICON_DIR="$ROOT/crates/bitinf-desktop/assets/icons"
if [[ ! -f "$ICON_DIR/icon_512x512.png" ]]; then
  echo "install-linux.sh: missing icons in $ICON_DIR (run scripts/desktop/generate-icons.py)" >&2
  exit 1
fi

mkdir -p "${DEST}/bin"
install -m755 "$BINARY" "${DEST}/bin/bitinf-desktop"
if [[ -n "$BITINF_BIN" ]]; then
  install -m755 "$BITINF_BIN" "${DEST}/bin/bitinf"
fi

for size in 32 128 256 512; do
  icon_target="${DEST}/share/icons/hicolor/${size}x${size}/apps"
  mkdir -p "$icon_target"
  install -m644 "$ICON_DIR/icon_${size}x${size}.png" \
    "${icon_target}/bitinf-desktop.png"
done

DESKTOP_TARGET="${DEST}/share/applications/bitinf-desktop.desktop"
mkdir -p "$(dirname "$DESKTOP_TARGET")"
sed "s|^Exec=.*|Exec=\"${PREFIX}/bin/bitinf-desktop\"|" \
  "$ROOT/scripts/desktop/bitinf-desktop.desktop" > "$DESKTOP_TARGET"
chmod 644 "$DESKTOP_TARGET"

mkdir -p "${DEST}/share/doc/bitinf-desktop"
install -m644 "$ROOT/scripts/desktop/README.md" \
  "${DEST}/share/doc/bitinf-desktop/README.md"

echo "Installed BitInf desktop to ${DEST:-/}"
echo "  desktop entry: $DESKTOP_TARGET"
if [[ -n "$BITINF_BIN" ]]; then
  echo "  bundled engine launcher: ${DEST}/bin/bitinf"
else
  echo "  --model mode needs a separate bitinf binary (BITINF_BIN, sibling, or PATH)"
fi
