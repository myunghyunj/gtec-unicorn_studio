param(
    [switch]$Launch,
    [switch]$Simulate,
    [string]$LaunchArgsB64 = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs = @()
)

$ErrorActionPreference = "Stop"
trap {
    Write-Host ""
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    if ($Launch -and [Environment]::UserInteractive -and (-not $env:CI)) {
        try {
            [void](Read-Host "First-time setup failed. Press Enter to close")
        } catch {}
    }
    exit 1
}
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$ReqFile = Join-Path $RepoRoot "requirements.txt"
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPythonW = Join-Path $VenvDir "Scripts\pythonw.exe"
$StampFile = Join-Path $VenvDir ".unicorn_setup_complete"

if (-not (Test-Path $ReqFile)) {
    throw "Missing requirements.txt at $ReqFile"
}

function Get-RequirementsSha256 {
    return (Get-FileHash -Algorithm SHA256 -Path $ReqFile).Hash.ToLowerInvariant()
}

function Test-UnicornImports {
    param([string]$PythonExe)
    if (-not (Test-Path $PythonExe)) { return $false }
    & $PythonExe -c "import PySide6, pyqtgraph, numpy, scipy, gpype, gtec_unicorn"
    return ($LASTEXITCODE -eq 0)
}

function Format-Win32Arg {
    param([string]$Arg)
    if ($null -eq $Arg) { return '""' }
    if ($Arg.Length -eq 0) { return '""' }
    if ($Arg -notmatch '[\s"]') { return $Arg }
    $sb = [System.Text.StringBuilder]::new()
    [void]$sb.Append('"')
    $bs = 0
    foreach ($ch in $Arg.ToCharArray()) {
        if ($ch -eq '\') {
            $bs++
        } elseif ($ch -eq '"') {
            [void]$sb.Append(('\' * ($bs * 2 + 1)))
            [void]$sb.Append('"')
            $bs = 0
        } else {
            if ($bs -gt 0) {
                [void]$sb.Append(('\' * $bs))
                $bs = 0
            }
            [void]$sb.Append($ch)
        }
    }
    if ($bs -gt 0) {
        [void]$sb.Append(('\' * ($bs * 2)))
    }
    [void]$sb.Append('"')
    return $sb.ToString()
}

function Resolve-UserWorkDir {
    $docs = [Environment]::GetFolderPath("MyDocuments")
    if ($docs -and (Test-Path $docs -PathType Container)) { return $docs }
    if ($env:USERPROFILE -and (Test-Path $env:USERPROFILE -PathType Container)) { return $env:USERPROFILE }
    return $RepoRoot
}

$ExpectedSha = Get-RequirementsSha256
$StampMatches = $false
if ((Test-Path $VenvPython) -and (Test-Path $StampFile)) {
    $ExistingSha = (Get-Content -Raw -Encoding UTF8 -Path $StampFile).Trim().ToLowerInvariant()
    if ($ExistingSha -eq $ExpectedSha) {
        $StampMatches = Test-UnicornImports -PythonExe $VenvPython
    }
}

if (-not $StampMatches) {
    Write-Host "=== gtec-Unicorn Studio — Windows First-Time Setup ===" -ForegroundColor Cyan
    Write-Host "Installing Python dependencies directly from PyPI into .venv."
    Write-Host "Note: gpype 4.2.0 and gtec-unicorn 2.0.0 are governed by g.tec's Non-Commercial License (GNCL)."
    Write-Host "No separate Unicorn Hybrid Black device license code is required."
    Write-Host ""

    if (Test-Path $StampFile) {
        Remove-Item -Force $StampFile -ErrorAction SilentlyContinue
    }

    $UvCmd = Get-Command uv -ErrorAction SilentlyContinue
    $HasVenv = (Test-Path $VenvPython) -and (Test-Path (Join-Path $VenvDir "pyvenv.cfg"))
    if ($UvCmd) {
        Write-Host "Using uv to create/reconcile .venv (Python 3.12) and install requirements.txt..."
        if (-not $HasVenv) {
            & uv venv .venv --python 3.12
            if ($LASTEXITCODE -ne 0) { throw "uv venv failed" }
        }
        & uv pip install --python $VenvPython -r $ReqFile
        if ($LASTEXITCODE -ne 0) { throw "uv pip install failed" }
    } else {
        if (-not $HasVenv) {
            $PyCmd = Get-Command py -ErrorAction SilentlyContinue
            if ($PyCmd) {
                & py -3 -m venv .venv
            } else {
                $PythonCmd = Get-Command python -ErrorAction SilentlyContinue
                if (-not $PythonCmd) {
                    throw "Python 3.10-3.14 (x64) or uv is required. Install Python from https://www.python.org/downloads/windows/ and re-run."
                }
                & python -m venv .venv
            }
            if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
        }
        & $VenvPython -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
        & $VenvPython -m pip install -r $ReqFile
        if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
    }

    Write-Host "Verifying installed Python dependencies..."
    if (-not (Test-UnicornImports -PythonExe $VenvPython)) {
        throw "Dependency import check failed (PySide6, pyqtgraph, numpy, scipy, gpype, gtec_unicorn)."
    }

    [System.IO.File]::WriteAllText(
        $StampFile,
        "$ExpectedSha`n",
        [System.Text.UTF8Encoding]::new($false)
    )

    Write-Host ""
    Write-Host "Setup complete!" -ForegroundColor Green
}

if ($Launch) {
    $LaunchArgs = [System.Collections.Generic.List[string]]::new()
    if (-not [string]::IsNullOrWhiteSpace($LaunchArgsB64)) {
        $RawBytes = [Convert]::FromBase64String($LaunchArgsB64)
        $Decoded = [System.Text.Encoding]::UTF8.GetString($RawBytes)
        if ($Decoded.EndsWith([char]0)) {
            $Decoded = $Decoded.Substring(0, $Decoded.Length - 1)
        }
        foreach ($item in $Decoded.Split([char]0)) {
            [void]$LaunchArgs.Add($item)
        }
    }
    if ($ForwardArgs -and $ForwardArgs.Count -gt 0) {
        $startIdx = 0
        if ($ForwardArgs[0] -eq "--") { $startIdx = 1 }
        for ($i = $startIdx; $i -lt $ForwardArgs.Count; $i++) {
            [void]$LaunchArgs.Add([string]$ForwardArgs[$i])
        }
    }
    if ($Simulate -and (-not $LaunchArgs.Contains("--simulate"))) {
        [void]$LaunchArgs.Add("--simulate")
    }

    $UserWorkDir = Resolve-UserWorkDir
    $Exe = Join-Path $RepoRoot "gtec-Unicorn-Studio.exe"
    if (Test-Path $Exe) {
        if ($LaunchArgs.Count -gt 0) {
            $QuotedArgs = ($LaunchArgs | ForEach-Object { Format-Win32Arg $_ }) -join " "
            Start-Process -FilePath $Exe -ArgumentList $QuotedArgs -WorkingDirectory $UserWorkDir
        } else {
            Start-Process -FilePath $Exe -WorkingDirectory $UserWorkDir
        }
    } else {
        $PyLauncher = if (Test-Path $VenvPythonW) { $VenvPythonW } else { $VenvPython }
        $FullArgs = @("-B", (Join-Path $RepoRoot "view_eeg.py")) + $LaunchArgs.ToArray()
        $QuotedArgs = ($FullArgs | ForEach-Object { Format-Win32Arg $_ }) -join " "
        Start-Process -FilePath $PyLauncher -ArgumentList $QuotedArgs -WorkingDirectory $UserWorkDir
    }
}
