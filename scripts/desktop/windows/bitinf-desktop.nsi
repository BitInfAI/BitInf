; BitInf Desktop NSIS installer script (per-user, no admin required).
; Build from a Windows checkout with NSIS 3:
;   makensis /DAPP_VERSION=0.1.0 scripts\desktop\windows\bitinf-desktop.nsi
; Optional defines:
;   /DBITINF_BINARY=C:\path\bitinf-desktop.exe
;   /DBITINF_ENGINE=C:\path\bitinf.exe
;   /DOUTPUT_DIR=C:\path\dist

Unicode true

!ifndef APP_VERSION
  !define APP_VERSION "0.1.0"
!endif
!ifndef APP_VERSION_QUAD
  !define APP_VERSION_QUAD "0.1.0.0"
!endif
!ifndef ROOT
  !define ROOT "${__FILEDIR__}\..\..\.."
!endif
!ifndef BITINF_BINARY
  !define BITINF_BINARY "${ROOT}\target\release\bitinf-desktop.exe"
!endif
!ifndef BITINF_ENGINE
  !define BITINF_ENGINE "${ROOT}\target\release\bitinf.exe"
!endif
; Optional WebView2 loader DLL (x64/WebView2Loader.dll from the
; webview2-com-sys cargo crate). wry's Windows executable imports it.
!ifndef WEBVIEW2_LOADER
  !define WEBVIEW2_LOADER ""
!endif
!ifndef OUTPUT_DIR
  !define OUTPUT_DIR "${ROOT}\dist"
!endif

Name "BitInf ${APP_VERSION}"
OutFile "${OUTPUT_DIR}\BitInf-${APP_VERSION}-windows-x64-setup.exe"
InstallDir "$LOCALAPPDATA\Programs\BitInf"
InstallDirRegKey HKCU "Software\BitInf" "InstallDir"
RequestExecutionLevel user
ShowInstDetails show

VIProductVersion "${APP_VERSION_QUAD}"
VIAddVersionKey "ProductName" "BitInf"
VIAddVersionKey "CompanyName" "BitInf contributors"
VIAddVersionKey "FileDescription" "BitInf Desktop installer"
VIAddVersionKey "FileVersion" "${APP_VERSION}"
VIAddVersionKey "ProductVersion" "${APP_VERSION}"
VIAddVersionKey "LegalCopyright" "MIT License"

!include "MUI2.nsh"
!define MUI_ICON "${ROOT}\crates\bitinf-desktop\assets\icons\icon.ico"
!define MUI_ABORTWARNING

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Section "BitInf Desktop" SecMain
  SectionIn RO
  SetOutPath "$INSTDIR"
  File "/oname=bitinf-desktop.exe" "${BITINF_BINARY}"

  ; Install the external engine launcher alongside the desktop binary when it
  ; exists at build time so --model/--tokenizer can find its sibling `bitinf`.
  !if /FileExists "${BITINF_ENGINE}"
    File "/oname=bitinf.exe" "${BITINF_ENGINE}"
  !endif
  !if /FileExists "${WEBVIEW2_LOADER}"
    File "/oname=WebView2Loader.dll" "${WEBVIEW2_LOADER}"
  !endif

  WriteUninstaller "$INSTDIR\uninstall.exe"
  CreateShortcut "$SMPROGRAMS\BitInf.lnk" "$INSTDIR\bitinf-desktop.exe"
  CreateShortcut "$DESKTOP\BitInf.lnk" "$INSTDIR\bitinf-desktop.exe"

  WriteRegStr HKCU "Software\BitInf" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\BitInf" "DisplayName" "BitInf"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\BitInf" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\BitInf" "Publisher" "BitInf contributors"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\BitInf" "DisplayIcon" "$INSTDIR\bitinf-desktop.exe"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\BitInf" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\BitInf" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\BitInf" "NoRepair" 1
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\BitInf.lnk"
  Delete "$SMPROGRAMS\BitInf.lnk"
  RMDir /r "$INSTDIR"
  DeleteRegKey HKCU "Software\BitInf"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\BitInf"
SectionEnd
