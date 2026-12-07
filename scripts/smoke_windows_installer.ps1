param([Parameter(Mandatory)][string]$Installer)
$ErrorActionPreference = "Stop"
$root = Join-Path ([IO.Path]::GetTempPath()) ("unicorn-install-" + [guid]::NewGuid())
$dest = Join-Path $root "gtec-Unicorn Studio"
$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = "$env:WINDIR\Fonts"
$env:PYTHONUTF8 = "1"

function Run-Checked([string]$file, [string]$arguments) {
    $process = Start-Process -FilePath $file -ArgumentList $arguments -PassThru
    if (!$process.WaitForExit(120000)) {
        $process.Kill()
        throw "Timed out waiting for $file $arguments"
    }
    if ($process.ExitCode -ne 0) { throw "$file exited with $($process.ExitCode)" }
}

function Run-Installer([string]$file) { Run-Checked $file "/S /D=$dest" }
function Uninstall-Viewer { Run-Checked "$dest\Uninstall.exe" "/S _?=$dest" }

try {
    Run-Installer $Installer
    $candidateVersion = (Get-Item -LiteralPath "$dest\gtec-Unicorn-Studio.exe").VersionInfo.ProductVersion
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$dest\scripts\setup_windows.ps1"
    if ($LASTEXITCODE -ne 0) { throw "First-run dependency setup failed" }
    $expected = (Get-FileHash -Algorithm SHA256 -LiteralPath "$dest\requirements.txt").Hash
    if ((Get-Content -Raw -LiteralPath "$dest\.venv\.unicorn_setup_complete").Trim() -ine $expected) {
        throw "Setup did not record the installed requirements"
    }
    foreach ($launch in 1..2) { Run-Checked "$dest\gtec-Unicorn-Studio.exe" "--help" }
    & "$dest\.venv\Scripts\python.exe" -I -W error::ResourceWarning "$PSScriptRoot\smoke_installed_payload.py" $dest
    if ($LASTEXITCODE -ne 0) { throw "Installed payload smoke test failed" }

    Uninstall-Viewer

    # Exercise the actual previous public v1.0.0 installer before upgrading in place.
    $previous = Join-Path $root "unicorn-viewer-1.0.0-windows-x64-setup.exe"
    $releaseUrl = "https://github.com/myunghyunj/gtec-unicorn_studio/releases/download/v1.0.0"
    Invoke-WebRequest -Uri "$releaseUrl/unicorn-viewer-1.0.0-windows-x64-setup.exe" -OutFile $previous
    $knownHash = "00dfe0b85c5cc941dcb633c3fe21b093581739d923b7e6f20527642d803b3422"
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $previous).Hash -ine $knownHash) {
        throw "Previous release installer failed its published SHA-256 check"
    }
    Run-Installer $previous
    $legacyKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\UnicornViewer"
    $key = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\gtecUnicornStudio"
    if ((Get-ItemPropertyValue $legacyKey -Name DisplayVersion) -ne "1.0.0") { throw "Previous install failed" }
    $recording = Join-Path $dest "keep-me.gteg"
    $plugin = Join-Path $dest "plugins\keep-me.py"
    Set-Content -LiteralPath $recording -Value "recording sentinel" -NoNewline
    New-Item -ItemType Directory -Force -Path (Join-Path $dest "plugins\alpha_ring_runner\__pycache__") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $dest "docs\previews") | Out-Null
    Set-Content -LiteralPath $plugin -Value "# user plugin" -NoNewline
    # Pre-populate retired v1.2.0 built-in plugin & doc files to exercise SecMain upgrade cleanup alongside user plugins.
    Set-Content -LiteralPath (Join-Path $dest "plugins\alpha_bar_trainer.py") -Value "# retired v1.2.0 plugin" -NoNewline
    Set-Content -LiteralPath (Join-Path $dest "plugins\alpha_ring_runner\plugin.py") -Value "# retired v1.2.0 runner" -NoNewline
    Set-Content -LiteralPath (Join-Path $dest "plugins\alpha_ring_runner\plugin.json") -Value "{}" -NoNewline
    Set-Content -LiteralPath (Join-Path $dest "plugins\alpha_ring_runner\__pycache__\plugin.cpython-312.pyc") -Value "pyc" -NoNewline
    Set-Content -LiteralPath (Join-Path $dest "docs\ALPHA_RING_RUNNER_SPEC.md") -Value "# retired spec" -NoNewline
    Set-Content -LiteralPath (Join-Path $dest "docs\previews\plugin-alpha-calm-dark.png") -Value "png" -NoNewline
    Set-Content -LiteralPath (Join-Path $dest "docs\previews\plugin-alpha-calm-light.png") -Value "png" -NoNewline
    Run-Installer $Installer
    if ((Get-ItemPropertyValue $key -Name DisplayVersion) -ne $candidateVersion -or
        (Test-Path -LiteralPath $legacyKey) -or
        !(Test-Path -LiteralPath "$dest\gtec-Unicorn-Studio.exe") -or
        (Test-Path -LiteralPath "$dest\Unicorn-Viewer.exe") -or
        (Test-Path -LiteralPath "$dest\Unicorn-Viewer.bat") -or
        !(Test-Path -LiteralPath "$dest\plugins\doodle_jump\protocol.py") -or
        (Test-Path -LiteralPath "$dest\plugins\alpha_bar_trainer.py") -or
        (Test-Path -LiteralPath "$dest\plugins\alpha_ring_runner") -or
        (Test-Path -LiteralPath "$dest\docs\ALPHA_RING_RUNNER_SPEC.md") -or
        (Test-Path -LiteralPath "$dest\docs\previews\plugin-alpha-calm-dark.png") -or
        (Test-Path -LiteralPath "$dest\docs\previews\plugin-alpha-calm-light.png") -or
        (Get-Content -Raw -LiteralPath $recording) -cne "recording sentinel" -or
        (Get-Content -Raw -LiteralPath $plugin) -cne "# user plugin") {
        throw "Upgrade failed to install the candidate or preserve user data"
    }
    Uninstall-Viewer
    if ((Test-Path -LiteralPath "$dest\plugins\doodle_jump\protocol.py") -or
        (Get-Content -Raw -LiteralPath $recording) -cne "recording sentinel" -or
        (Get-Content -Raw -LiteralPath $plugin) -cne "# user plugin") {
        throw "Managed-file uninstall or user-file preservation failed"
    }
} finally {
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force }
}
