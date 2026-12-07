; Per-user Windows x64 installer for gtec-Unicorn Studio (GNCL-compliant, modeled on nd2wsi-viewer).
; Invoked by packaging/build_windows.py via makensis.
Unicode true
RequestExecutionLevel user
ManifestSupportedOS all
ManifestDPIAware true

!include "MUI2.nsh"
!include "x64.nsh"

!ifndef APP_VERSION
  !error "APP_VERSION is required"
!endif
!ifndef PAYLOAD_DIR
  !error "PAYLOAD_DIR is required"
!endif
!ifndef OUTPUT_FILE
  !error "OUTPUT_FILE is required"
!endif
!ifndef ICON_FILE
  !error "ICON_FILE is required"
!endif

!define APP_NAME "gtec-Unicorn Studio"
!define APP_EXE "gtec-Unicorn-Studio.exe"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\gtecUnicornStudio"
!define LEGACY_UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\UnicornViewer"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "${OUTPUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\gtec-Unicorn Studio"
InstallDirRegKey HKCU "${UNINSTALL_KEY}" "InstallLocation"
SetCompressor /SOLID lzma

!define MUI_ICON "${ICON_FILE}"
!define MUI_UNICON "${ICON_FILE}"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\${APP_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "Launch ${APP_NAME} (runs first-time PyPI setup if needed)"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "..\LICENSE"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_OK|MB_ICONSTOP "${APP_NAME} requires 64-bit Windows."
    Abort
  ${EndIf}

  ; When upgrading from v1.0.x/v1.1.x ("Unicorn Viewer") without a /D= override or existing
  ; gtecUnicornStudio install, default $INSTDIR to the legacy InstallLocation so upgrades
  ; reuse the user's existing .venv and preserve user data/plugins in place.
  ReadRegStr $1 HKCU "${UNINSTALL_KEY}" "InstallLocation"
  ${If} $1 == ""
  ${AndIf} $INSTDIR == "$LOCALAPPDATA\Programs\gtec-Unicorn Studio"
    ReadRegStr $0 HKCU "${LEGACY_UNINSTALL_KEY}" "InstallLocation"
    ${If} $0 != ""
    ${AndIf} ${FileExists} "$0\*.*"
      StrCpy $INSTDIR $0
    ${EndIf}
  ${EndIf}
FunctionEnd

Section "gtec-Unicorn Studio" SecMain
  SectionIn RO
  SetOutPath "$INSTDIR"
  File /r "${PAYLOAD_DIR}\*.*"

  ; Clean up legacy v1.0.x/v1.1.x Unicorn Viewer launcher filenames and retired v1.2.0 built-in plugins during in-place upgrade
  Delete "$INSTDIR\Unicorn-Viewer.exe"
  Delete "$INSTDIR\Unicorn-Viewer.bat"
  Delete "$INSTDIR\plugins\alpha_bar_trainer.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\__init__.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\canvas_widgets.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\engine.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\experiment_store.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\plugin.json"
  Delete "$INSTDIR\plugins\alpha_ring_runner\plugin.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\spectrogram_buffer.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\workspace.py"
  RMDir /r "$INSTDIR\plugins\alpha_ring_runner\__pycache__"
  RMDir "$INSTDIR\plugins\alpha_ring_runner"
  Delete "$INSTDIR\docs\ALPHA_RING_RUNNER_SPEC.md"
  Delete "$INSTDIR\docs\previews\plugin-alpha-calm-dark.png"
  Delete "$INSTDIR\docs\previews\plugin-alpha-calm-light.png"
  Delete "$DESKTOP\Unicorn Viewer.lnk"
  Delete "$SMPROGRAMS\Unicorn Viewer\Unicorn Viewer.lnk"
  Delete "$SMPROGRAMS\Unicorn Viewer\Unicorn Viewer (Simulation).lnk"
  Delete "$SMPROGRAMS\Unicorn Viewer\Uninstall Unicorn Viewer.lnk"
  RMDir "$SMPROGRAMS\Unicorn Viewer"
  ReadRegStr $0 HKCU "${LEGACY_UNINSTALL_KEY}" "InstallLocation"
  ${If} $0 == ""
  ${OrIf} $0 == "$INSTDIR"
  ${OrIfNot} ${FileExists} "$0\Uninstall.exe"
    DeleteRegKey HKCU "${LEGACY_UNINSTALL_KEY}"
  ${EndIf}

  WriteUninstaller "$INSTDIR\Uninstall.exe"

  ; Start shortcuts in user Documents so relative outputs never land inside $INSTDIR
  SetOutPath "$DOCUMENTS"
  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME} (Simulation).lnk" "$INSTDIR\${APP_EXE}" "--simulate" "$INSTDIR\${APP_EXE}" 0
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
  SetOutPath "$INSTDIR"

  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "gtec-Unicorn Studio Contributors"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\${APP_EXE}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME} (Simulation).lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk"
  RMDir "$SMPROGRAMS\${APP_NAME}"

  ; Delete ONLY managed application files and managed subdirectories.
  ; NEVER run recursive RMDir /r "$INSTDIR" so user recordings/data are preserved!
  Delete "$INSTDIR\view_eeg.py"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\pyproject.toml"
  Delete "$INSTDIR\requirements.txt"
  Delete "$INSTDIR\READ-ME.txt"
  Delete "$INSTDIR\gtec-Unicorn-Studio.bat"
  Delete "$INSTDIR\${APP_EXE}"
  Delete "$INSTDIR\Unicorn-Viewer.bat"
  Delete "$INSTDIR\Unicorn-Viewer.exe"
  Delete "$INSTDIR\Uninstall.exe"

  ; Remove ONLY built-in shipped plugin files so custom user plugins in $INSTDIR\plugins survive!
  Delete "$INSTDIR\plugins\alpha_ring_runner\__init__.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\canvas_widgets.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\engine.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\experiment_store.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\plugin.json"
  Delete "$INSTDIR\plugins\alpha_ring_runner\plugin.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\spectrogram_buffer.py"
  Delete "$INSTDIR\plugins\alpha_ring_runner\workspace.py"
  RMDir /r "$INSTDIR\plugins\alpha_ring_runner\__pycache__"
  RMDir "$INSTDIR\plugins\alpha_ring_runner"

  Delete "$INSTDIR\plugins\doodle_jump\__init__.py"
  Delete "$INSTDIR\plugins\doodle_jump\archive_timeline.py"
  Delete "$INSTDIR\plugins\doodle_jump\canvas.py"
  Delete "$INSTDIR\plugins\doodle_jump\engine.py"
  Delete "$INSTDIR\plugins\doodle_jump\hud_widgets.py"
  Delete "$INSTDIR\plugins\doodle_jump\plugin.json"
  Delete "$INSTDIR\plugins\doodle_jump\plugin.py"
  Delete "$INSTDIR\plugins\doodle_jump\protocol.py"
  Delete "$INSTDIR\plugins\doodle_jump\session_tape.py"
  Delete "$INSTDIR\plugins\doodle_jump\spectrogram_buffer.py"
  Delete "$INSTDIR\plugins\doodle_jump\workspace.py"
  RMDir /r "$INSTDIR\plugins\doodle_jump\__pycache__"
  RMDir "$INSTDIR\plugins\doodle_jump"

  Delete "$INSTDIR\plugins\__init__.py"
  Delete "$INSTDIR\plugins\alpha_bar_trainer.py"
  RMDir /r "$INSTDIR\plugins\__pycache__"
  RMDir "$INSTDIR\plugins"

  RMDir /r "$INSTDIR\src"
  RMDir /r "$INSTDIR\docs"
  RMDir /r "$INSTDIR\assets"
  RMDir /r "$INSTDIR\scripts"
  RMDir /r "$INSTDIR\.venv"
  RMDir /r "$INSTDIR\__pycache__"
  RMDir "$INSTDIR"

  DeleteRegKey HKCU "${UNINSTALL_KEY}"
  DeleteRegKey HKCU "${LEGACY_UNINSTALL_KEY}"
SectionEnd
