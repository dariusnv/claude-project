# Builds larp.exe and larp-diag.exe for every x64 CPU with AVX2 (x86-64-v3).
# Use this when the build runs on a CPU with AVX-512 (Ryzen 7000 and newer,
# Intel 11th gen and newer) but the game must start on an AVX2-only CPU
# (Intel 4th to 10th gen, AMD Zen 3 and older). A build made without this
# flag stops on those CPUs with 0xC000001D (invalid instruction).
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools\build-windows-intel.ps1
#
# Needs Rust stable, the Visual Studio 2022 C++ Build Tools and dxc.exe from
# the Windows 10/11 SDK, the same as a normal build.

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root 'dist\intel-x86-64-v3'
$target = Join-Path $root 'target\release\larp.exe'

Push-Location $root
try {
    $env:RUSTFLAGS = '-C target-cpu=x86-64-v3'
    if (-not $env:LARP_DXC_JOBS) {
        $env:LARP_DXC_JOBS = [string][Environment]::ProcessorCount
    }

    New-Item -ItemType Directory -Force -Path $out | Out-Null

    Write-Host 'Building larp.exe for x86-64-v3 (AVX2)...'
    cargo build --release -p larp
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Copy-Item -LiteralPath $target -Destination (Join-Path $out 'larp.exe') -Force

    Write-Host 'Building larp-diag.exe for x86-64-v3 (AVX2, diagnostics)...'
    cargo build --release -p larp --features diagnostics
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Copy-Item -LiteralPath $target -Destination (Join-Path $out 'larp-diag.exe') -Force

    Write-Host ''
    Write-Host "Done. Copy both files into the Larp\bin folder: $out"
    Get-ChildItem -LiteralPath $out -Filter '*.exe' |
        ForEach-Object { '{0}  {1:N0} bytes  {2}' -f $_.Name, $_.Length, (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash }
}
finally {
    Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    Pop-Location
}
