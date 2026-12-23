<#
.SYNOPSIS
    Windows setup helper for sky-dive-dsh.

.DESCRIPTION
    Creates a Python virtual environment, installs Python dependencies,
    downloads the ASR/VAD models, pulls the local Ollama model, and prints
    the remaining DSH plugin step. It never changes the DSH profile.

.PARAMETER DryRun
    Show what would be done without creating files, downloading models, or
    calling Ollama.

.PARAMETER SkipDeps
    Skip pip install of requirements.txt.

.PARAMETER SkipModels
    Skip ASR/VAD model downloads.

.PARAMETER SkipOllama
    Skip Ollama service/model checks.

.EXAMPLE
    .\setup.ps1

.EXAMPLE
    .\setup.ps1 -SkipOllama -SkipDeps
#>
param(
    [switch]$DryRun,
    [switch]$SkipDeps,
    [switch]$SkipModels,
    [switch]$SkipOllama
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$AsrDir = Join-Path $RepoRoot "models\asr"
$VadDir = Join-Path $RepoRoot "models\vad"
$AsrUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2"
$VadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
$OllamaModel = "qwen3.5:4b"

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "== $Message ==" -ForegroundColor Cyan
}

function Write-Ok([string]$Message) {
    Write-Host "  [ok] $Message" -ForegroundColor Green
}

function Write-Info([string]$Message) {
    Write-Host "  [info] $Message" -ForegroundColor Gray
}

function Write-Note([string]$Message) {
    Write-Host "  [note] $Message" -ForegroundColor Yellow
}

function Invoke-Download([string]$Url, [string]$Destination) {
    $partial = "$Destination.part"
    if (Test-Path -LiteralPath $partial) {
        Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
    }
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        Write-Info "Downloading $Url"
        # --ssl-no-revoke avoids a common Windows Schannel revocation-check
        # failure on proxy/VPN connections to GitHub release assets.
        & curl.exe --ssl-no-revoke -fL --retry 3 --retry-delay 2 --connect-timeout 30 -o $partial $Url
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $partial)) {
            Move-Item -LiteralPath $partial -Destination $Destination -Force
            return
        }
        if (Test-Path -LiteralPath $partial) {
            Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
        }
        Write-Note "curl download failed; trying Invoke-WebRequest. If GitHub is blocked, start a proxy/accelerator and retry."
    }
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $partial -TimeoutSec 300
    Move-Item -LiteralPath $partial -Destination $Destination -Force
}

function Get-PythonCandidate {
    $candidates = @()
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        foreach ($version in @("3.12", "3.11", "3.10")) {
            $candidates += [PSCustomObject]@{
                Command = "py"
                Prefix = @("-$version")
                Label = "py -$version"
            }
        }
    }
    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($python) {
        $candidates += [PSCustomObject]@{
            Command = "python"
            Prefix = @()
            Label = "python"
        }
    }

    $probe = "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
    foreach ($candidate in $candidates) {
        try {
            $probeArgs = @($candidate.Prefix) + @("-c", $probe)
            & $candidate.Command @probeArgs 2>$null
            if ($LASTEXITCODE -eq 0) {
                return $candidate
            }
        } catch {
            continue
        }
    }
    return $null
}

if ($env:OS -ne "Windows_NT") {
    Write-Host "sky-dive-dsh requires Windows 10/11." -ForegroundColor Red
    exit 1
}

Write-Host "sky-dive-dsh one-click setup" -ForegroundColor Cyan
Write-Host "Repository: $RepoRoot"
if ($DryRun) {
    Write-Note "Dry run: no files will be created and no downloads will run."
}

# ---------------------------------------------------------------- Python venv
$UseUvForDeps = $false
Write-Step "1/4 Python virtual environment"
if (-not (Test-Path -LiteralPath $VenvPython)) {
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($DryRun) {
        if ($uv) {
            Write-Info "Using uv (preferred) with Python 3.12"
            Write-Info "Would run: uv venv --seed --python 3.12 .venv"
        } else {
            $candidate = Get-PythonCandidate
            if ($null -eq $candidate) {
                Write-Host "  Python 3.10+ was not found. Install Python 3.12 from https://www.python.org/downloads/windows/ (enable 'Add python.exe to PATH'), then rerun." -ForegroundColor Red
                exit 1
            }
            Write-Info "Using $($candidate.Label)"
            Write-Info "Would run: $($candidate.Label) -m venv .venv"
        }
    } else {
        if ($uv) {
            Write-Info "Using uv (preferred) with Python 3.12"
            & $uv.Source venv --seed --python 3.12 (Join-Path $RepoRoot ".venv")
            if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $VenvPython)) {
                $UseUvForDeps = $true
            } else {
                Write-Note "uv venv failed; falling back to system Python."
            }
        }
        if (-not (Test-Path -LiteralPath $VenvPython)) {
            $candidate = Get-PythonCandidate
            if ($null -eq $candidate) {
                Write-Host "  Python 3.10+ was not found. Install Python 3.12 from https://www.python.org/downloads/windows/ (enable 'Add python.exe to PATH'), then rerun." -ForegroundColor Red
                exit 1
            }
            Write-Info "Using $($candidate.Label)"
            $venvArgs = @($candidate.Prefix) + @("-m", "venv", (Join-Path $RepoRoot ".venv"))
            & $candidate.Command @venvArgs
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $VenvPython)) {
                Write-Host "  Failed to create .venv." -ForegroundColor Red
                exit 1
            }
        }
    }
}
if (Test-Path -LiteralPath $VenvPython) {
    $version = & $VenvPython --version 2>&1
    Write-Ok "$version at $VenvPython"
} else {
    Write-Info "Would create $VenvPython"
}

# ---------------------------------------------------------------- Dependencies
Write-Step "2/4 Python dependencies"
if ($SkipDeps) {
    Write-Info "Skipped because -SkipDeps was given."
} elseif ($DryRun) {
    Write-Info "Would install requirements into .venv"
} else {
    Write-Info "Installing requirements (this can take a few minutes on the first run)..."
    if ($UseUvForDeps -and (Get-Command uv -ErrorAction SilentlyContinue)) {
        & uv pip install --python $VenvPython -r (Join-Path $RepoRoot "requirements.txt")
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  uv pip install failed." -ForegroundColor Red
            exit 1
        }
    } else {
        & $VenvPython -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) {
            Write-Note "pip upgrade failed; continuing with the existing pip."
        }
        & $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt")
        if ($LASTEXITCODE -ne 0) {
            Write-Host "  pip install failed." -ForegroundColor Red
            exit 1
        }
    }
    Write-Ok "Python dependencies installed"
}

# ---------------------------------------------------------------- Ear models
Write-Step "3/4 Ear models (ASR / VAD)"
$asrModel = Join-Path $AsrDir "model.int8.onnx"
$asrTokens = Join-Path $AsrDir "tokens.txt"
$vadFile = Join-Path $VadDir "silero_vad.onnx"

if ($SkipModels) {
    Write-Info "Skipped because -SkipModels was given."
} elseif ($DryRun) {
    if (-not (Test-Path -LiteralPath $asrModel)) {
        Write-Info "Would download ASR archive: $AsrUrl"
    }
    if (-not (Test-Path -LiteralPath $vadFile)) {
        Write-Info "Would download VAD: $VadUrl"
    }
} else {
    New-Item -ItemType Directory -Force -Path $AsrDir, $VadDir | Out-Null
    if ((Test-Path -LiteralPath $asrModel) -and (Test-Path -LiteralPath $asrTokens)) {
        Write-Ok "ASR model already present"
    } else {
        $archive = Join-Path $env:TEMP "sky-dive-dsh-asr.tar.bz2"
        try {
            Invoke-Download -Url $AsrUrl -Destination $archive
            $extract = Join-Path $env:TEMP "sky-dive-dsh-asr-extract"
            if (Test-Path -LiteralPath $extract) {
                Remove-Item -LiteralPath $extract -Recurse -Force
            }
            New-Item -ItemType Directory -Force -Path $extract | Out-Null
            # Use Python's bz2/tarfile support. Some Windows tar builds lack a
            # bzip2 filter and fail with "unable to run program bzip2 -d".
            $extractCode = "import sys, tarfile, warnings; warnings.filterwarnings('ignore'); tf=tarfile.open(sys.argv[1], 'r:bz2'); tf.extractall(sys.argv[2]); tf.close()"
            & $VenvPython -c $extractCode $archive $extract
            if ($LASTEXITCODE -ne 0) {
                throw "tar extraction failed"
            }
            $foundModel = Get-ChildItem -LiteralPath $extract -Recurse -File -Filter "model.int8.onnx" | Select-Object -First 1
            $foundTokens = Get-ChildItem -LiteralPath $extract -Recurse -File -Filter "tokens.txt" | Select-Object -First 1
            if ($null -eq $foundModel -or $null -eq $foundTokens) {
                throw "model.int8.onnx or tokens.txt not found in archive"
            }
            Copy-Item -LiteralPath $foundModel.FullName -Destination $asrModel -Force
            Copy-Item -LiteralPath $foundTokens.FullName -Destination $asrTokens -Force
            Write-Ok "ASR model installed"
            Remove-Item -LiteralPath $extract -Recurse -Force -ErrorAction SilentlyContinue
            Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
        } catch {
            Write-Host "  ASR model download failed: $($_.Exception.Message)" -ForegroundColor Red
            Write-Host "  Manual download: $AsrUrl" -ForegroundColor Red
            exit 1
        }
    }
    if (Test-Path -LiteralPath $vadFile) {
        Write-Ok "VAD model already present"
    } else {
        try {
            Invoke-Download -Url $VadUrl -Destination $vadFile
            Write-Ok "VAD model installed"
        } catch {
            Write-Host "  VAD model download failed: $($_.Exception.Message)" -ForegroundColor Red
            Write-Host "  Manual download: $VadUrl" -ForegroundColor Red
            exit 1
        }
    }
}

# ---------------------------------------------------------------- Ollama
function Find-OllamaExecutable {
    $cmd = Get-Command ollama.exe -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $commonPaths = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"),
        (Join-Path $env:LOCALAPPDATA "Ollama\ollama.exe"),
        (Join-Path $env:ProgramFiles "Ollama\ollama.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "Ollama\ollama.exe")
    )
    foreach ($candidate in $commonPaths) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return $candidate
        }
    }
    $process = Get-Process ollama -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($process -and $process.Path -and (Test-Path -LiteralPath $process.Path)) {
        return $process.Path
    }
    return $null
}

Write-Step "4/4 Ollama local cerebellum (optional but recommended)"
$ollamaReady = $false
if ($SkipOllama) {
    Write-Info "Skipped because -SkipOllama was given."
} else {
    $api = "http://127.0.0.1:11434/api/tags"
    $running = $false
    try {
        $tagsResponse = Invoke-RestMethod -Uri $api -TimeoutSec 3
        $running = $true
    } catch {
        $running = $false
        $tagsResponse = $null
    }
    $ollama = Find-OllamaExecutable
    if ($DryRun) {
        if ($running) {
            $models = @($tagsResponse.models)
            if ($models.name -contains $OllamaModel -or (($models | ForEach-Object { $_.name }) -match [regex]::Escape($OllamaModel))) {
                Write-Ok "Ollama is running and $OllamaModel is already pulled"
            } else {
                Write-Info "Ollama is running; would pull $OllamaModel if missing."
            }
            $ollamaReady = $true
        } elseif ($ollama) {
            Write-Info "Would ensure Ollama is running and pull $OllamaModel if missing."
            $ollamaReady = $true
        } else {
            Write-Note "Ollama is not installed. Install it from https://ollama.com/download, then run: ollama pull $OllamaModel"
        }
    } else {
        if (-not $running -and $ollama) {
            Write-Info "Ollama is not running; trying to start 'ollama serve'..."
            try {
                Start-Process -FilePath $ollama -ArgumentList "serve" -WindowStyle Hidden | Out-Null
            } catch {
                Write-Note "Could not start Ollama automatically: $($_.Exception.Message)"
            }
            for ($i = 0; $i -lt 20; $i++) {
                Start-Sleep -Milliseconds 1000
                try {
                    $tagsResponse = Invoke-RestMethod -Uri $api -TimeoutSec 2
                    $running = $true
                    break
                } catch {
                    $running = $false
                }
            }
        }
        if (-not $running) {
            if ($ollama) {
                Write-Note "Ollama is not reachable at http://127.0.0.1:11434. Start the Ollama app, then run 'ollama pull $OllamaModel'."
            } else {
                Write-Note "Ollama is not installed. Install it from https://ollama.com/download, then run: ollama pull $OllamaModel"
            }
        } else {
            $models = @($tagsResponse.models)
            $hasModel = $false
            foreach ($model in $models) {
                if ($model.name -eq $OllamaModel -or $model.name -like "$OllamaModel*") {
                    $hasModel = $true
                    break
                }
            }
            if ($hasModel) {
                Write-Ok "Ollama is running and $OllamaModel is already pulled"
                $ollamaReady = $true
            } else {
                Write-Info "Pulling $OllamaModel (this may take a few minutes)..."
                $pulled = $false
                if ($ollama) {
                    & $ollama pull $OllamaModel
                    $pulled = ($LASTEXITCODE -eq 0)
                }
                if (-not $pulled) {
                    try {
                        $body = @{ name = $OllamaModel; stream = $false } | ConvertTo-Json
                        Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:11434/api/pull" -Body $body -ContentType "application/json" -TimeoutSec 1800 | Out-Null
                        $pulled = $true
                    } catch {
                        Write-Note "Ollama model pull failed: $($_.Exception.Message)"
                    }
                }
                if ($pulled) {
                    Write-Ok "Ollama model ready"
                    $ollamaReady = $true
                } else {
                    Write-Note "Could not pull $OllamaModel. Run 'ollama pull $OllamaModel' manually."
                }
            }
        }
    }
}

if ($DryRun) {
    Write-Host ""
    Write-Host "Dry run complete. No changes were made." -ForegroundColor Green
    exit 0
}

Write-Host ""
Write-Host "Python environment and ear models are ready." -ForegroundColor Green
Write-Host ""
Write-Host "Next: add the DSH plugin (DSH itself cannot be installed by this script):" -ForegroundColor Cyan
Write-Host "  1. Open DSH: Plugins -> Add plugin"
Write-Host "  2. Choose Git URL: https://github.com/hzhfjfj/sky-dive-dsh"
Write-Host "     (or Local directory: $RepoRoot\dsh-plugin)"
Write-Host "  3. Set projectDir = $RepoRoot and pythonExe = $VenvPython"
Write-Host "  4. Disable any old Voice Ring plugin, then enable sky-dive-dsh."
Write-Host ""
Write-Host "Alternative DSH CLI install (adjust the profile name if needed):"
Write-Host "  npx @deepseek-ai/dsh plugin --profile desktop add github:hzhfjfj/sky-dive-dsh"
Write-Host ""
Write-Host "Start or re-enable the DSH plugin and verify:"
Write-Host "  http://127.0.0.1:8765/status"
Write-Host ""
Write-Host "Say the wake word (default: Xiaodi) plus your request once the plugin is active."
Write-Host ""
if (-not $ollamaReady -and -not $SkipOllama) {
    Write-Note "Ollama was not confirmed ready; the local cerebellum/eyes may stay unavailable until you install/start it."
    exit 1
}
