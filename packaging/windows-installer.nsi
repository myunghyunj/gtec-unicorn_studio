; Per-user Windows x64 installer for Unicorn Viewer (GNCL-compliant, modeled on nd2wsi-viewer).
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

!define APP_NAME "Unicorn Viewer"
!define APP_EXE "Unicorn-Viewer.exe"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\UnicornViewer"

Name "${APP_NAME} ${APP_VERSION}"
OutFile "${OUTPUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\Unicorn Viewer"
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
FunctionEnd

Section "Unicorn Viewer" SecMain
  SectionIn RO
  SetOutPath "$INSTDIR"
  File /r "${PAYLOAD_DIR}\*.*"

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
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "Unicorn Viewer Contributors"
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
  Delete "$INSTDIR\analyze_unicorn_check.py"
  Delete "$INSTDIR\eeg_band_guide.py"
  Delete "$INSTDIR\eeg_band_panel.py"
  Delete "$INSTDIR\eeg_canvas.py"
  Delete "$INSTDIR\eeg_channel_dsp.py"
  Delete "$INSTDIR\eeg_colormaps.py"
  Delete "$INSTDIR\eeg_controls.py"
  Delete "$INSTDIR\eeg_cursor.py"
  Delete "$INSTDIR\eeg_detail.py"
  Delete "$INSTDIR\eeg_detail_widgets.py"
  Delete "$INSTDIR\eeg_glass.py"
  Delete "$INSTDIR\eeg_gteg_import.py"
  Delete "$INSTDIR\eeg_materials.py"
  Delete "$INSTDIR\eeg_montage.py"
  Delete "$INSTDIR\eeg_motion.py"
  Delete "$INSTDIR\eeg_nf_dsp.py"
  Delete "$INSTDIR\eeg_plugin_catalog.py"
  Delete "$INSTDIR\eeg_plugin_host.py"
  Delete "$INSTDIR\eeg_plugin_sdk.py"
  Delete "$INSTDIR\eeg_record_control.py"
  Delete "$INSTDIR\eeg_recording.py"
  Delete "$INSTDIR\eeg_spectrum.py"
  Delete "$INSTDIR\eeg_stream.py"
  Delete "$INSTDIR\eeg_toolbar.py"
  Delete "$INSTDIR\eeg_typography.py"
  Delete "$INSTDIR\eeg_updates.py"
  Delete "$INSTDIR\eeg_window.py"
  Delete "$INSTDIR\eeg_workspace_widgets.py"
  Delete "$INSTDIR\gteg_format.py"
  Delete "$INSTDIR\nf_doodle_engine.py"
  Delete "$INSTDIR\nf_doodle_plugin.py"
  Delete "$INSTDIR\nf_doodle_replay.py"
  Delete "$INSTDIR\unicorn_hardware_check.py"
  Delete "$INSTDIR\view_eeg.py"

  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\THIRD_PARTY_NOTICES.md"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\PLUGIN_ARCHITECTURE.md"
  Delete "$INSTDIR\CUSTOM_PLUGINS.md"
  Delete "$INSTDIR\DOODLE_PLUGIN_SPEC.md"
  Delete "$INSTDIR\CONTRIBUTING.md"
  Delete "$INSTDIR\pyproject.toml"
  Delete "$INSTDIR\requirements.txt"
  Delete "$INSTDIR\READ-ME.txt"
  Delete "$INSTDIR\Unicorn-Viewer.bat"
  Delete "$INSTDIR\${APP_EXE}"
  Delete "$INSTDIR\Uninstall.exe"

  ; Remove ONLY built-in shipped plugin files so custom user plugins in $INSTDIR\plugins survive!
  Delete "$INSTDIR\plugins\doodle_jump\__init__.py"
  Delete "$INSTDIR\plugins\doodle_jump\archive_timeline.py"
  Delete "$INSTDIR\plugins\doodle_jump\canvas.py"
  Delete "$INSTDIR\plugins\doodle_jump\engine.py"
  Delete "$INSTDIR\plugins\doodle_jump\hud_widgets.py"
  Delete "$INSTDIR\plugins\doodle_jump\plugin.json"
  Delete "$INSTDIR\plugins\doodle_jump\plugin.py"
  Delete "$INSTDIR\plugins\doodle_jump\session_tape.py"
  Delete "$INSTDIR\plugins\doodle_jump\workspace.py"
  RMDir /r "$INSTDIR\plugins\doodle_jump\__pycache__"
  RMDir "$INSTDIR\plugins\doodle_jump"

  Delete "$INSTDIR\plugins\__init__.py"
  Delete "$INSTDIR\plugins\alpha_bar_trainer.py"
  RMDir /r "$INSTDIR\plugins\__pycache__"
  RMDir "$INSTDIR\plugins"

  RMDir /r "$INSTDIR\previews"
  RMDir /r "$INSTDIR\assets"
  RMDir /r "$INSTDIR\scripts"
  RMDir /r "$INSTDIR\.venv"
  RMDir /r "$INSTDIR\__pycache__"
  RMDir "$INSTDIR"

  DeleteRegKey HKCU "${UNINSTALL_KEY}"
SectionEnd
