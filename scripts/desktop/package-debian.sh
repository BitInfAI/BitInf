#!/usr/bin/env bash
# Build a Debian .deb (or stop after staging its tree with --stage-only).
set -euo pipefail
LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage: scripts/desktop/package-debian.sh [OPTIONS]

Options:
  --binary PATH      bitinf-desktop executable to package
  --bitinf-bin PATH  optional `bitinf` executable installed as /usr/bin/bitinf
                     for --model/--tokenizer spawn mode
  --output DIR       directory for the staged tree and .deb (default: <repo>/dist)
  --arch ARCH        Debian architecture (default: dpkg --print-architecture or
                     mapped from uname: x86_64->amd64, aarch64->arm64, armv7l->armhf)
  --stage-only       create the package tree and DEBIAN/ metadata, do not call dpkg-deb
  -h, --help         show this help

Metadata templates live in scripts/desktop/debian/ (control.in, postinst,
copyright). When dpkg-deb is absent the staged tree is left in place and the
script reports that the .deb was not built.
EOF
}

BINARY=""
BITINF_BIN=""
OUTPUT="$ROOT/dist"
ARCH=""
STAGE_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary)
      [[ $# -ge 2 ]] || { echo "package-debian.sh: --binary needs a path" >&2; exit 2; }
      BINARY="$2"
      shift 2
      ;;
    --bitinf-bin)
      [[ $# -ge 2 ]] || { echo "package-debian.sh: --bitinf-bin needs a path" >&2; exit 2; }
      BITINF_BIN="$2"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || { echo "package-debian.sh: --output needs a directory" >&2; exit 2; }
      OUTPUT="$2"
      shift 2
      ;;
    --arch)
      [[ $# -ge 2 ]] || { echo "package-debian.sh: --arch needs a value" >&2; exit 2; }
      ARCH="$2"
      shift 2
      ;;
    --stage-only)
      STAGE_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "package-debian.sh: unknown argument: $1" >&2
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
  echo "package-debian.sh: executable not found or not executable: $BINARY" >&2
  exit 1
fi
if [[ -n "$BITINF_BIN" && ! -x "$BITINF_BIN" ]]; then
  echo "package-debian.sh: --bitinf-bin not found or not executable: $BITINF_BIN" >&2
  exit 1
fi

if [[ -z "$ARCH" ]]; then
  if command -v dpkg >/dev/null 2>&1; then
    ARCH="$(dpkg --print-architecture)"
  else
    case "$(uname -m)" in
      x86_64|amd64) ARCH="amd64" ;;
      aarch64|arm64) ARCH="arm64" ;;
      armv7l|armhf) ARCH="armhf" ;;
      *)
        echo "package-debian.sh: unsupported architecture $(uname -m); pass --arch" >&2
        exit 1
        ;;
    esac
  fi
fi
if [[ ! "$ARCH" =~ ^[a-z0-9]+$ ]]; then
  echo "package-debian.sh: invalid Debian architecture: $ARCH" >&2
  exit 1
fi

VERSION_OUTPUT="$("$BINARY" --version)"
VERSION="${VERSION_OUTPUT##* }"
if [[ ! "$VERSION" =~ ^[0-9A-Za-z._+-]+$ ]]; then
  echo "package-debian.sh: could not parse version from: $VERSION_OUTPUT" >&2
  exit 1
fi

DEBIAN_DIR="$ROOT/scripts/desktop/debian"
STAGE="$OUTPUT/bitinf-desktop_${VERSION}_${ARCH}"
DEB="$OUTPUT/bitinf-desktop_${VERSION}_${ARCH}.deb"
rm -rf "$STAGE"
mkdir -p "$OUTPUT"

INSTALL_ARGS=(--binary "$BINARY" --prefix /usr --destdir "$STAGE")
if [[ -n "$BITINF_BIN" ]]; then
  INSTALL_ARGS+=(--bitinf-bin "$BITINF_BIN")
fi
"$ROOT/scripts/desktop/install-linux.sh" "${INSTALL_ARGS[@]}" >/dev/null

mkdir -p "$STAGE/DEBIAN"
INSTALLED_SIZE="$(du -sk "$STAGE" | awk '{print $1}')"
sed \
  -e "s/@VERSION@/${VERSION}/g" \
  -e "s/@ARCH@/${ARCH}/g" \
  -e "s/@INSTALLED_SIZE@/${INSTALLED_SIZE}/g" \
  "$DEBIAN_DIR/control.in" > "$STAGE/DEBIAN/control"
chmod 644 "$STAGE/DEBIAN/control"
install -m755 "$DEBIAN_DIR/postinst" "$STAGE/DEBIAN/postinst"
mkdir -p "$STAGE/usr/share/doc/bitinf-desktop"
install -m644 "$DEBIAN_DIR/copyright" "$STAGE/usr/share/doc/bitinf-desktop/copyright"

for field in Package Version Architecture Depends Description; do
  grep -q "^${field}:" "$STAGE/DEBIAN/control" || {
    echo "package-debian.sh: generated control lacks $field" >&2
    exit 1
  }
done

if [[ "$STAGE_ONLY" -eq 1 ]]; then
  echo "Staged $STAGE (BitInf $VERSION, $ARCH); skipped dpkg-deb (--stage-only)"
elif command -v dpkg-deb >/dev/null 2>&1; then
  dpkg-deb --build --root-owner-group "$STAGE" "$DEB"
  [[ -f "$DEB" ]] || { echo "package-debian.sh: dpkg-deb produced no $DEB" >&2; exit 1; }
  echo "Packaged $DEB (BitInf $VERSION, $ARCH)"
else
  echo "Staged $STAGE (BitInf $VERSION, $ARCH); dpkg-deb not found, .deb not built" >&2
fi
