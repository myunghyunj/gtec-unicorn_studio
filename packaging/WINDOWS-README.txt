Unicorn Viewer — Windows x64 Distribution
==========================================

Quick Start
-----------
1. Install Python 3.10-3.14 (64-bit) from https://www.python.org/downloads/windows/
   (or install `uv` from https://docs.astral.sh/uv/).
2. Double-click `Unicorn-Viewer.exe`.
   - On first launch, Unicorn Viewer will prompt to run `scripts\setup_windows.ps1`,
     which creates a local `.venv` and installs PySide6, gpype 4.2.0, and
     gtec-unicorn 2.0.0 directly from PyPI.
   - To try simulation mode from PowerShell or Command Prompt:
       .\Unicorn-Viewer.exe --simulate
3. For a live Unicorn Hybrid Black headset:
   - Pair the headset in Windows Settings -> Bluetooth & devices.
   - Close Unicorn Suite or any other EEG app using the headset.
   - Double-click `Unicorn-Viewer.exe`.

Licensing Note (g.tec GNCL Compliance)
--------------------------------------
This distribution contains MIT-licensed viewer, archive, DSP, and plugin SDK source
code plus the native `Unicorn-Viewer.exe` launcher. It does NOT redistribute g.tec
vendor binaries. `gpype 4.2.0` and `gtec-unicorn 2.0.0` are installed directly from
PyPI into `.venv` under g.tec's Non-Commercial License (GNCL). As of g.Pype 4.2.0 /
gtec-unicorn 2.0.0, no separate Unicorn device license code is required.
