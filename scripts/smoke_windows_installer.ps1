param([Parameter(Mandatory)][string]$Installer)
$ErrorActionPreference = "Stop"
$root = Join-Path ([IO.Path]::GetTempPath()) ("unicorn-install-" + [guid]::NewGuid())
$dest = Join-Path $root "Unicorn Viewer"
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
    $candidateVersion = (Get-Item -LiteralPath "$dest\Unicorn-Viewer.exe").VersionInfo.ProductVersion
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$dest\scripts\setup_windows.ps1"
    if ($LASTEXITCODE -ne 0) { throw "First-run dependency setup failed" }
    $expected = (Get-FileHash -Algorithm SHA256 -LiteralPath "$dest\requirements.txt").Hash
    if ((Get-Content -Raw -LiteralPath "$dest\.venv\.unicorn_setup_complete").Trim() -ine $expected) {
        throw "Setup did not record the installed requirements"
    }
    foreach ($launch in 1..2) { Run-Checked "$dest\Unicorn-Viewer.exe" "--help" }
    & "$dest\.venv\Scripts\python.exe" -I -W error::ResourceWarning "$PSScriptRoot\smoke_guided_payload.py" $dest
    if ($LASTEXITCODE -ne 0) { throw "Guided Demo failed in installed payload" }

    Uninstall-Viewer

    # Exercise the actual previous public installer before upgrading in place.
    $previous = Join-Path $root "unicorn-viewer-1.0.0-windows-x64-setup.exe"
    $releaseUrl = "https://github.com/myunghyunj/gtec_unicorn-viewer/releases/download/v1.0.0"
    Invoke-WebRequest -Uri "$releaseUrl/unicorn-viewer-1.0.0-windows-x64-setup.exe" -OutFile $previous
    $knownHash = "00dfe0b85c5cc941dcb633c3fe21b093581739d923b7e6f20527642d803b3422"
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $previous).Hash -ine $knownHash) {
        throw "Previous release installer failed its published SHA-256 check"
    }
    Run-Installer $previous
    $key = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\UnicornViewer"
    if ((Get-ItemPropertyValue $key -Name DisplayVersion) -ne "1.0.0") { throw "Previous install failed" }
    $recording = Join-Path $dest "keep-me.gteg"
    $plugin = Join-Path $dest "plugins\keep-me.py"
    Set-Content -LiteralPath $recording -Value "recording sentinel" -NoNewline
    Set-Content -LiteralPath $plugin -Value "# user plugin" -NoNewline
    Run-Installer $Installer
    if ((Get-ItemPropertyValue $key -Name DisplayVersion) -ne $candidateVersion -or
        !(Test-Path -LiteralPath "$dest\plugins\doodle_jump\protocol_adapter.py") -or
        (Get-Content -Raw -LiteralPath $recording) -cne "recording sentinel" -or
        (Get-Content -Raw -LiteralPath $plugin) -cne "# user plugin") {
        throw "Upgrade failed to install the candidate or preserve user data"
    }
    Uninstall-Viewer
    if ((Test-Path -LiteralPath "$dest\plugins\doodle_jump\protocol_adapter.py") -or
        (Get-Content -Raw -LiteralPath $recording) -cne "recording sentinel" -or
        (Get-Content -Raw -LiteralPath $plugin) -cne "# user plugin") {
        throw "Managed-file uninstall or user-file preservation failed"
    }
} finally {
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force }
}
