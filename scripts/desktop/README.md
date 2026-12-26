# BitInf desktop packaging

This directory carries the cross-platform packaging helpers for
`crates/bitinf-desktop`. The app is a native `wry` + `tao` WebView window over
the local BitInf HTTP server (embedded Reference Web UI, or a spawned
`bitinf serve` for a model). No Node/Tauri CLI is involved.

## Files

- `generate-icons.py` — deterministic PNG/ICO/ICNS icon generator (Python stdlib; `iconutil` only for the `.icns` container).
- `package-macos.sh` — builds a minimal `BitInf.app` bundle.
- `test-package-macos.sh` — headless packaging smoke test.
- `smoke-macos.sh` — bounded interactive macOS smoke test (launch native window, System Events window check, optional screenshot, close button, verify process/server cleanup).
- `install-linux.sh` — Linux prefix/DESTDIR install (binary, icons, desktop entry, optional sibling `bitinf`).
- `package-linux.sh` — builds an AppImage-style `BitInf.AppDir` (`AppRun`, `usr/bin`, desktop entry, icons).
- `package-debian.sh` + `debian/` — stages a Debian package tree and runs `dpkg-deb --build` when available.
- `test-packaging-scripts.sh` — structural tests for all packaging scripts/templates.
- `windows/` — NSIS installer script, Windows application manifest and README.
- `bitinf-desktop.desktop` — Linux desktop entry template.
- `../../crates/bitinf-desktop/assets/icons/` — generated `icon.png` (1024),
  `icon_512x512.png`, `icon_256x256.png`, `icon_128x128.png`,
  `icon_32x32.png`, `icon.ico` (256, PNG-compressed) and `AppIcon.icns`.

Regenerate the icons with:

```sh
python3 scripts/desktop/generate-icons.py
```

## macOS `.app`

```sh
# release build if target/release/bitinf-desktop is missing:
scripts/desktop/package-macos.sh
# or package an existing binary (for example the debug build):
scripts/desktop/package-macos.sh --binary target/debug/bitinf-desktop --output dist --no-sign
# open it:
open dist/BitInf.app
```

`package-macos.sh` creates:

```text
BitInf.app/Contents/MacOS/bitinf-desktop      # copied binary
BitInf.app/Contents/Info.plist                # rendered by `bitinf-desktop --print-info-plist`
BitInf.app/Contents/PkgInfo                   # APPL????
BitInf.app/Contents/Resources/AppIcon.icns
```

The bundle identifier is `ai.bitinf.desktop`, the executable is
`bitinf-desktop`, and `CFBundleShortVersionString`/`CFBundleVersion` come from
the binary's `--version` (`CARGO_PKG_VERSION`). `Info.plist` also advertises
`NSAllowsLocalNetworking` for the loopback HTTP server and
`NSHighResolutionCapable`.

By default `package-macos.sh` ad-hoc signs the bundle (`codesign --sign -`)
and verifies it. Use `--sign IDENTITY` for a Developer ID identity, or
`--no-sign`. Developer ID signing, hardened runtime, notarization and DMG
creation are not implemented here.

The bundle contains only `bitinf-desktop` by default. Embedded mode needs no
other binary; `--model` mode needs a `bitinf` executable resolvable through
`--server-bin`, `BITINF_BIN`, a sibling path, or `PATH`. Pass
`--bitinf-bin /path/to/bitinf` to copy it next to `bitinf-desktop` inside
`Contents/MacOS` as the sibling executable.

Headless smoke test:

```sh
scripts/desktop/test-package-macos.sh
# or: BITINF_DESKTOP_BIN=target/debug/bitinf-desktop scripts/desktop/test-package-macos.sh
```

Interactive native-window smoke test (requires a macOS GUI session, System Events
Accessibility permission, `timeout` from coreutils, and optionally Screen
Recording permission for `screencapture`):

```sh
scripts/desktop/smoke-macos.sh --screenshot /tmp/bitinf-desktop-smoke.png
```

It starts `bitinf-desktop --port 0` (embedded server) in the background, waits
for the `http://127.0.0.1:<port>/` stderr line, checks the `BitInf ...` window
via System Events, optionally raises it and captures its window region, clicks
the standard red close button, waits for the process to exit and verifies the
embedded server's `/health` URL no longer answers. The same script accepts
`--binary path/to/BitInf.app/Contents/MacOS/bitinf-desktop` to test the
packaged binary.

## Windows notes

The supported build is the normal Cargo binary:

```powershell
cargo build -p bitinf-desktop --release --target x86_64-pc-windows-msvc
```

- `windows/bitinf-desktop.nsi` is a per-user NSIS 3 installer (Start Menu and
  Desktop shortcuts, uninstaller, Add/Remove Programs registry entries). Build
  it with `makensis /DAPP_VERSION=0.1.0 scripts\desktop\windows\bitinf-desktop.nsi`.
  Pass `/DBITINF_BINARY=...` / `/DBITINF_ENGINE=...` to override the binaries.
  The NSIS script was not executed on macOS; it is structurally checked by
  `test-packaging-scripts.sh`.
- The native window needs the Microsoft Edge **WebView2 Runtime** on the
  machine; `--browser` uses `cmd /C start "" URL` instead and has no WebView2
  requirement. `--check` and `--help` are headless.
- For `--model/--tokenizer`, install `bitinf.exe` next to `bitinf-desktop.exe`
  (the NSIS script does this when `BITINF_ENGINE` exists at build time), or pass
  `--server-bin`, set `BITINF_BIN`, or put `bitinf.exe` on `PATH`.
- `WebView2Loader.dll` (x64, from `webview2-com-sys`) must sit next to
  `bitinf-desktop.exe`; pass `/DWEBVIEW2_LOADER=...` when building the installer
  to include it.
- Headless `bitinf-desktop.exe --version/--check` and the silent NSIS
  installer/uninstaller were validated under Wine 10.0 (amd64 Debian trixie with
  `wine64` + `wine32:i386` + Xvfb); see `windows/README.md`. Wine 8.0 (bookworm)
  lacks `bcryptprimitives.dll` and failed to load the exes.
- `windows/bitinf-desktop.exe.manifest` declares DPI awareness and common
  controls. For the GNU Windows target, `crates/bitinf-desktop/build.rs` embeds
  the manifest, `assets/icons/icon.ico` and a `VERSIONINFO` resource into
  `bitinf-desktop.exe` with `x86_64-w64-mingw32-windres` (no Rust dependency);
  MSVC/other toolchains build without those resources and emit a cargo warning.
  The NSIS installer embeds `VIProductVersion`/version keys of its own.
- The single-instance lock and focus signal use per-user files in the temp
  directory (`bitinf-desktop-<user>.lock/.url/.focus`) with `File::try_lock`
  (`LockFileEx` on Windows); no tray icon is installed.
- Closing the window quits and stops the embedded server/child process.

## Linux notes

Build the native target with the WebKitGTK/GTK development packages installed
(for example `libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `libsoup-3.0-dev`,
`pkg-config`, and a C compiler on Debian/Ubuntu; package names vary by distro):

```sh
cargo build -p bitinf-desktop --release
```

- Without a display, or with `--no-default-features`, use `--check`/`--help` or
  `--browser` (which calls `xdg-open`). The native GTK path is not validated in
  this repository's macOS CI.
- Install into a prefix or DESTDIR staging tree (icons, hicolor entries,
  desktop file, docs; optional sibling `bitinf`):

```sh
scripts/desktop/install-linux.sh --prefix "$HOME/.local"
# with a bundled engine launcher for --model mode:
scripts/desktop/install-linux.sh --bitinf-bin /path/to/bitinf
# staged packaging:
scripts/desktop/install-linux.sh --binary target/debug/bitinf-desktop --prefix /usr --destdir /tmp/root
```

- Build an AppImage-style AppDir (no appimagetool/mksquashfs required for the
  layout; pack it with appimagetool separately if desired):

```sh
scripts/desktop/package-linux.sh --binary target/debug/bitinf-desktop --output dist
# optional --bitinf-bin /path/to/bitinf installs usr/bin/bitinf next to the app
```

- Build a Debian package (uses `dpkg-deb` when present; on macOS the script
  stages the tree and reports that the `.deb` was not built):

```sh
scripts/desktop/package-debian.sh --binary target/debug/bitinf-desktop --output dist
# or structural staging only:
scripts/desktop/package-debian.sh --binary target/debug/bitinf-desktop --arch arm64 --stage-only
```

  The generated `DEBIAN/control` depends on `libgtk-3-0`,
  `libwebkit2gtk-4.1-0`, `libsoup-3.0-0`, `libjavascriptcoregtk-4.1-0` and
  `xdg-utils`, and suggests `bitinf` for engine-backed `--model` mode.

- AppImage binary creation, RPM packaging and desktop-file validation against a
  real desktop environment are not included.

## Structural packaging test

```sh
scripts/desktop/test-packaging-scripts.sh
```

It checks shell/Python syntax, Linux install staging, AppDir contents, Debian
staging metadata/files and the Windows NSIS/manifest/README structure without
opening a window or requiring NSIS/appimagetool.

## Version / About / update check

- The native window title is `BitInf <version>`. The page gets a small
  bottom-right **About BitInf** button (injected by
  `gui::about_script()` in the main frame) showing the desktop version, MIT
  license, server origin and a Reference project link. External HTTP(S) links open
  in the system browser.
- The embedded server exposes `GET /api/desktop/version` returning
  `{"app":"bitinf-desktop","version":"...","web_ui_assets":55}`. This route is
  only present in embedded mode; `--model` mode serves the spawned
  `bitinf serve` routes and does not include it.
- There is no remote update check/endpoint in the desktop shell. Release-feed
  update logic remains in the existing BitInf CLI/host slices; the macOS bundle
  is unsigned ad-hoc by default and has no Sparkle/Tauri-style updater.
