$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$pythonExe = Join-Path $projectRoot ".venv\Scripts\python.exe"
$appExe = Join-Path $projectRoot ".venv\Scripts\la-mmarag.exe"
$url = "http://127.0.0.1:8001"

if (-not (Test-Path $pythonExe)) {
    Write-Host "[ERROR] Python environment not found at .venv. Run: python -m venv .venv" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $appExe)) {
    Write-Host "[*] Installing project into .venv..." -ForegroundColor Yellow
    & $pythonExe -m pip install -e .
}

function Test-Ollama {
    try {
        $null = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
        return $true
    } catch {
        return $false
    }
}

if (-not (Test-Ollama)) {
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if (-not $ollamaCmd) {
        Write-Host "[ERROR] Ollama is not installed or not in PATH." -ForegroundColor Red
        exit 1
    }

    Write-Host "[*] Starting Ollama service..." -ForegroundColor Yellow
    Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Minimized | Out-Null

    $ready = $false
    for ($i = 0; $i -lt 15; $i++) {
        Start-Sleep -Milliseconds 500
        if (Test-Ollama) {
            $ready = $true
            break
        }
    }

    if (-not $ready) {
        Write-Host "[ERROR] Ollama did not become ready on port 11434." -ForegroundColor Red
        exit 1
    }
}

Write-Host "[*] Opening browser at $url" -ForegroundColor Green
Start-Job -ScriptBlock {
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:8001"
} | Out-Null

Write-Host "[*] Starting LA-MMARAG server on port 8001..." -ForegroundColor Green
& $appExe serve --host 127.0.0.1 --port 8001
