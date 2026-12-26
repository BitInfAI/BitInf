# Windows packaging notes

## Build

```powershell
cargo build -p bitinf-desktop --release --target x86_64-pc-windows-msvc
```

The native window needs the **Microsoft Edge WebView2 Runtime**; `--browser`
falls back to `cmd /C start "" URL`, and `--check`/`--help` are headless.

## NSIS installer

`bitinf-desktop.nsi` is a per-user NSIS 3 installer (no administrator rights):

```powershell
# from the repository root on Windows, with NSIS 3 (makensis) installed
makensis /DAPP_VERSION=0.1.0 scripts\desktop\windows\bitinf-desktop.nsi
```

Optional defines:

- `/DAPP_VERSION=0.1.0 /DAPP_VERSION_QUAD=0.1.0.0` — installer display version and the four-part PE version resource (keep them in sync).
- `/DBITINF_BINARY=C:\path\bitinf-desktop.exe` — defaults to `target\release\bitinf-desktop.exe`.
- `/DBITINF_ENGINE=C:\path\bitinf.exe` — if the file exists at build time it is installed as `bitinf.exe` next to `bitinf-desktop.exe`. That sibling is what `--model PATH --tokenizer DIR` uses to spawn `bitinf serve`; without it, pass `--server-bin`, set `BITINF_BIN`, or put `bitinf.exe` on `PATH`.
- `/DWEBVIEW2_LOADER=C:\path\WebView2Loader.dll` — optional x64 `WebView2Loader.dll` from the `webview2-com-sys` cargo crate (`x64\WebView2Loader.dll`); when present it is installed next to `bitinf-desktop.exe`. The wry Windows executable imports this DLL, so a real WebView2 install needs it (or a copy on `PATH`). Locate it with:
  `Get-ChildItem "$env:USERPROFILE\.cargo\registry\src\*\webview2-com-sys-*\x64\WebView2Loader.dll" | Select-Object -First 1`
- `/DOUTPUT_DIR=C:\path\dist` — output directory (default `dist`).

The script creates Start Menu/Desktop shortcuts, a per-user uninstaller and
`HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\BitInf` registry
entries, and embeds installer PE version info (`VIProductVersion`/`VIAddVersionKey`).
It installs both binaries as plain files; the icon is passed to the NSIS UI.
For the GNU Windows target, `crates/bitinf-desktop/build.rs` embeds
`bitinf-desktop.exe.manifest` (DPI awareness / common controls),
`assets/icons/icon.ico` and a `VERSIONINFO` resource into `bitinf-desktop.exe`
with `x86_64-w64-mingw32-windres` (MSVC/other toolchains build without embedded
resources and emit a cargo warning). The NSIS script was validated with real
cross-built Windows binaries under Linux NSIS; Wine execution was not available
on the arm64 host.

The single-instance lock/focus uses per-user files in `%TEMP%` with
`File::try_lock` (`LockFileEx`). No tray icon is installed; closing the window
quits and stops the embedded server/child process.

## Wine validation (amd64 Linux)

The headless paths and NSIS installer were validated under **Wine 10.0**
(Debian trixie amd64 container, `wine64 10.0~repack-6` and
`wine32:i386 10.0~repack-6`, `xvfb`, `xauth`, USTC mirror):

```sh
dpkg --add-architecture i386
apt-get update
apt-get install -y --no-install-recommends wine64 wine32:i386 xvfb xauth
export WINEPREFIX=/wineprefix WINEDEBUG=-all
xvfb-run -a /usr/lib/wine/wine64 bitinf-desktop.exe --version
# bitinf-desktop 0.1.0
xvfb-run -a /usr/lib/wine/wine64 bitinf-desktop.exe --check
# check ok ... /api/desktop/version => 200
xvfb-run -a /usr/lib/wine/wine64 bitinf.exe --version
# bitinf 0.1.0
xvfb-run -a /usr/lib/wine/wine64 BitInf-0.1.0-windows-x64-setup.exe /S
# installs into %LOCALAPPDATA%\Programs\BitInf (Wine prefix)
xvfb-run -a /usr/lib/wine/wine64 uninstall.exe /S   # removes install dir + shortcuts
```

Notes:

- Debian's `wine64` package installs `/usr/lib/wine/wine64` (no `/usr/bin/wine`
  wrapper). Wine 10 needs `wine32:i386` for the 32-bit NSIS installer and the
  32-bit prefix parts; with wine64 only, the installer fails with
  `syswow64\ntdll.dll` missing (`c0000135`).
- Wine 8.0 (Debian bookworm) failed to load the 64-bit exes because it lacks
  `bcryptprimitives.dll`; Wine 10 provides it and the headless
  `--version`/`--check` commands pass.
- `WebView2Loader.dll` still has to sit next to `bitinf-desktop.exe` (the
  installer does this when `/DWEBVIEW2_LOADER=...` was supplied at build time).
- `--check` is headless and does not open a WebView2 window; native WebView2
  rendering on real Windows remains untested.
