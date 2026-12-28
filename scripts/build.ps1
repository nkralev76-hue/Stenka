param(
    [string]$Out = "build\Stenka.exe"
)
# Build Stenka (UCI engine) from src\engine with g++.
# Usage:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1
#         powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1 -Out build\Other.exe
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$sources = @(
    "src\engine\bitboard.cpp",
    "src\engine\eval.cpp",
    "src\engine\nnue.cpp",
    "src\engine\position.cpp",
    "src\engine\search.cpp",
    "src\engine\see.cpp",
    "src\engine\uci.cpp"
)
$flags = @("-std=c++17", "-O3", "-march=native", "-static", "-fno-exceptions", "-DNDEBUG")

$outPath = if ([System.IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $Root $Out }
$outDir = Split-Path -Parent $outPath
if ($outDir -and -not (Test-Path $outDir)) { New-Item -ItemType Directory -Path $outDir | Out-Null }

& g++ @flags -o $outPath @sources
if ($LASTEXITCODE -ne 0) {
    Write-Host "BUILD FAILED (exit $LASTEXITCODE)"
    exit $LASTEXITCODE
}
Write-Host "BUILD OK: $outPath"
