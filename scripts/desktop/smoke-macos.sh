#!/usr/bin/env bash
# Bounded macOS interactive smoke test for bitinf-desktop.
#
# Launches the native WebView with the in-process embedded server on an
# ephemeral port, verifies the process stays alive and the window exists via
# System Events, optionally captures the window region to a screenshot, clicks
# the red close button, and verifies the process exits and the server port is
# closed. Requires macOS GUI session + Accessibility permission for osascript;
# `timeout` (coreutils) for bounded osascript calls.
set -euo pipefail
LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="${BITINF_DESKTOP_BIN:-$ROOT/target/debug/bitinf-desktop}"
TIMEOUT_SECS=30
SCREENSHOT=""

usage() {
  cat <<'EOF'
Usage: scripts/desktop/smoke-macos.sh [OPTIONS]

Options:
  --binary PATH       bitinf-desktop executable (default: target/debug/bitinf-desktop)
  --timeout SECONDS   startup/window timeout (default: 30)
  --screenshot PATH   capture the BitInf window region to PATH (optional)
  -h, --help          show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary)
      [[ $# -ge 2 ]] || { echo "smoke-macos.sh: --binary needs a path" >&2; exit 2; }
      BIN="$2"
      shift 2
      ;;
    --timeout)
      [[ $# -ge 2 ]] || { echo "smoke-macos.sh: --timeout needs seconds" >&2; exit 2; }
      TIMEOUT_SECS="$2"
      shift 2
      ;;
    --screenshot)
      [[ $# -ge 2 ]] || { echo "smoke-macos.sh: --screenshot needs a path" >&2; exit 2; }
      SCREENSHOT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "smoke-macos.sh: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "smoke-macos.sh: this smoke test only runs on macOS" >&2
  exit 1
fi
if [[ ! -x "$BIN" ]]; then
  (cd "$ROOT" && cargo build -p bitinf-desktop --offline)
fi
[[ -x "$BIN" ]] || { echo "smoke-macos.sh: binary not found: $BIN" >&2; exit 1; }
command -v osascript >/dev/null 2>&1 || { echo "smoke-macos.sh: osascript not found" >&2; exit 1; }
command -v timeout >/dev/null 2>&1 || { echo "smoke-macos.sh: timeout (coreutils) not found" >&2; exit 1; }

TMP="$(mktemp -d "${TMPDIR:-/tmp}/bitinf-smoke.XXXXXX")"
OUT="$TMP/stdout.log"
ERR="$TMP/stderr.log"
PID=""
cleanup() {
  if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
    kill -TERM "$PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$PID" 2>/dev/null || break
      sleep 0.1
    done
    kill -KILL "$PID" 2>/dev/null || true
  fi
  if [[ -n "${KEEP_TMP:-}" ]]; then
    echo "logs kept at $TMP" >&2
  else
    rm -rf "$TMP"
  fi
}
trap cleanup EXIT

"$BIN" --port 0 >"$OUT" 2>"$ERR" &
PID=$!

# Wait for the embedded server URL line (emitted just before the window opens).
URL=""
deadline=$((SECONDS + TIMEOUT_SECS))
while (( SECONDS < deadline )); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "smoke-macos.sh: process exited before opening the window" >&2
    cat "$ERR" >&2
    exit 1
  fi
  URL="$(grep -oE 'http://127\.0\.0\.1:[0-9]+/' "$ERR" | head -1 || true)"
  if [[ -n "$URL" ]]; then
    break
  fi
  sleep 0.1
done
if [[ -z "$URL" ]]; then
  echo "smoke-macos.sh: timed out waiting for the server URL" >&2
  cat "$ERR" >&2
  exit 1
fi

# Wait for System Events to report the BitInf window and title.
WINDOW_NAME=""
WINDOW_COUNT=0
deadline=$((SECONDS + TIMEOUT_SECS))
while (( SECONDS < deadline )); do
  INFO="$(timeout 10 osascript -e \
    "tell application \"System Events\" to tell (first process whose unix id is $PID) to get {name of window 1, count of windows}" \
    2>/dev/null || true)"
  if [[ -n "$INFO" ]]; then
    WINDOW_NAME="${INFO%%, *}"
    WINDOW_COUNT="${INFO##*, }"
    if [[ "$WINDOW_NAME" == BitInf* && "$WINDOW_COUNT" =~ ^[0-9]+$ && "$WINDOW_COUNT" -ge 1 ]]; then
      break
    fi
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "smoke-macos.sh: process exited while waiting for a window" >&2
    cat "$ERR" >&2
    exit 1
  fi
  sleep 0.2
done
if [[ "$WINDOW_NAME" != BitInf* || "$WINDOW_COUNT" -lt 1 ]]; then
  echo "smoke-macos.sh: BitInf window not found (name='$WINDOW_NAME' count='$WINDOW_COUNT')" >&2
  cat "$ERR" >&2
  exit 1
fi
echo "window: \"$WINDOW_NAME\" (count=$WINDOW_COUNT)"

if [[ -n "$SCREENSHOT" ]]; then
  timeout 10 osascript -e \
    "tell application \"System Events\" to tell (first process whose unix id is $PID) to perform action \"AXRaise\" of window 1" \
    >/dev/null 2>&1 || true
  timeout 10 osascript -e \
    "tell application \"System Events\" to tell (first process whose unix id is $PID) to set frontmost to true" \
    >/dev/null 2>&1 || true
  sleep 0.5
  INFO="$(timeout 10 osascript -e \
    "tell application \"System Events\" to tell (first process whose unix id is $PID) to get {position of window 1, size of window 1}" \
    2>/dev/null || true)"
  if [[ -n "$INFO" ]] && command -v screencapture >/dev/null 2>&1; then
    RECT="$(echo "$INFO" | tr -d ',' | awk '{print $1","$2","$3","$4}')"
    if [[ "$RECT" =~ ^-?[0-9]+,-?[0-9]+,[0-9]+,[0-9]+$ ]]; then
      if timeout 10 screencapture -x -R"$RECT" "$SCREENSHOT" 2>/dev/null; then
        echo "screenshot: $SCREENSHOT ($RECT)"
      else
        echo "smoke-macos.sh: warning: screencapture failed" >&2
      fi
    fi
  fi
fi

# Click the standard red close button of window 1; this must hit our
# CloseRequested cleanup path and exit the whole process.
timeout 15 osascript -e \
  "tell application \"System Events\" to tell (first process whose unix id is $PID) to click button 1 of window 1" \
  >/dev/null
EXIT_OK=0
for _ in $(seq 1 60); do
  if ! kill -0 "$PID" 2>/dev/null; then
    EXIT_OK=1
    break
  fi
  sleep 0.1
done
if [[ "$EXIT_OK" -ne 1 ]]; then
  echo "smoke-macos.sh: process did not exit after window close" >&2
  cat "$ERR" >&2
  exit 1
fi
echo "window close: process exited"

# The embedded server must be gone with the process (port closes).
if timeout 3 curl --max-time 2 -fsS -o /dev/null "${URL}health" >/dev/null 2>&1; then
  echo "smoke-macos.sh: embedded server still answers at ${URL}health" >&2
  exit 1
fi
echo "server cleanup: ${URL}health no longer answers"
echo "macOS desktop smoke: ok"
