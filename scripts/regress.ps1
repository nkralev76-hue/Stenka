param(
    [string]$Exe = "",
    [switch]$SkipBuild
)
# Regression suite for Stenka:
#   1) build (unless -SkipBuild / -Exe given)
#   2) perft suite
#   3) Qe5 position search check (HCE: d4e5 at depth 5..10; NNUE/default: a winning move e1e8/d4e5/e1f1 at depth 5..10)
#   4) `go nodes` limit check
#   5) short UCI self-play smoke test
#   6) UCI ponder protocol (go ponder / ponderhit / stop)
#   7) Zobrist key/pawnKey random do/undo test (keytest)
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\regress.ps1
#        powershell -NoProfile -ExecutionPolicy Bypass -File scripts\regress.ps1 -Exe build\Stenka.exe -SkipBuild
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$scriptDir = Join-Path $PSScriptRoot "regress"
$failures = 0

function Invoke-Step([string]$name, [scriptblock]$body) {
    Write-Host ""
    Write-Host "=== $name ==="
    & $body
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $name (exit $LASTEXITCODE)"
        $script:failures++
    }
}

if (-not $Exe) {
    if (-not $SkipBuild) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build.ps1")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    $Exe = Join-Path $Root "build\Stenka.exe"
} elseif (-not [System.IO.Path]::IsPathRooted($Exe)) {
    $Exe = Join-Path $Root $Exe
}
if (-not (Test-Path $Exe)) {
    Write-Host "Executable not found: $Exe"
    exit 1
}
Write-Host "Testing: $Exe"

Invoke-Step "perft" { python (Join-Path $scriptDir "perft_suite.py") $Exe }
Invoke-Step "Qe5" { python (Join-Path $scriptDir "qe5_check.py") $Exe }
Invoke-Step "node limit" { python (Join-Path $scriptDir "node_limit_check.py") $Exe }
Invoke-Step "self-play smoke" { python (Join-Path $scriptDir "selfplay_check.py") $Exe }
Invoke-Step "ponder protocol" { python (Join-Path $scriptDir "ponder_check.py") $Exe }

Invoke-Step "keytest (Zobrist do/undo)" {
    $ktExe = Join-Path $env:TEMP "stenka_regress_keytest.exe"
    & g++ -std=c++17 -O2 -I "src\engine" -o $ktExe (Join-Path $scriptDir "keytest.cpp") "src\engine\bitboard.cpp" "src\engine\position.cpp" "src\engine\nnue.cpp"
    if ($LASTEXITCODE -ne 0) { return }
    & $ktExe | Select-Object -Last 8
}

Write-Host ""
if ($failures -eq 0) {
    Write-Host "ALL REGRESSION CHECKS PASSED"
    exit 0
} else {
    Write-Host "REGRESSION FAILURES: $failures"
    exit 1
}
