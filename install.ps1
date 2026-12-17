# Installs the latest build of this repo into ..\experiment-bin, the test install beside the owner's
# others: bin\larp.exe from the release build, bin\shader-replace (which build.rs compiles into
# target\shader-replace) and the launchers in docs\launchers. A missing folder is set up first from
# ..\builds\perf-stack: the D3D12 runtime, DLSS, the C++ runtime, game-dir.txt, the mods and the cache
# to start from, with data\ a junction to the shared ..\save, as in the owner's other installs.
# The save is backed up to ..\backups first, and builds.txt gets the commit installed.
# Build first: cargo build --release --locked. Run: pwsh -NoProfile -File install.ps1
$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$larp = Split-Path $repo
$dest = Join-Path $larp 'experiment-bin'
$from = Join-Path $larp 'builds\perf-stack'
$bin = Join-Path $dest 'bin'
$target = (cargo metadata --format-version 1 --no-deps --manifest-path (Join-Path $repo 'Cargo.toml') | ConvertFrom-Json).target_directory

if (Get-Process larp -ErrorAction SilentlyContinue | Where-Object Path -eq (Join-Path $bin 'larp.exe')) {
    throw 'experiment-bin\bin\larp.exe is running: close the game first.'
}
if (-not (Test-Path $bin)) {
    New-Item -ItemType Directory $bin, (Join-Path $dest 'logs') | Out-Null
    foreach ($part in 'D3D12', 'dlss', 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
        Copy-Item -Recurse (Join-Path $from "bin\$part") $bin
    }
    Copy-Item (Join-Path $from 'game-dir.txt') $dest
    New-Item -ItemType Directory (Join-Path $dest 'mods') | Out-Null
    Copy-Item -Recurse (Join-Path $from 'mods\Kerosene'), (Join-Path $from 'mods\Kerosene.asi') (Join-Path $dest 'mods')
    Copy-Item -Recurse (Join-Path $from 'cache') (Join-Path $dest 'cache')
    New-Item -ItemType Junction (Join-Path $dest 'data') -Target (Join-Path $larp 'save') | Out-Null
}

$commit = git -C $repo log -1 --format='%h %s'
$dirty = if (git -C $repo status --porcelain) { ' (with uncommitted changes)' } else { '' }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
Copy-Item -Recurse (Join-Path $larp 'save') (Join-Path $larp "backups\$stamp-pre-experiment-$($commit.Split(' ')[0])\save")

Copy-Item (Join-Path $target 'release\larp.exe') $bin -Force
# The spike profiler (crates\larp-gpu\src\prof.rs) names the stacks it writes from it.
Copy-Item (Join-Path $target 'release\larp.pdb') $bin -Force
$shaders = Join-Path $bin 'shader-replace'
if (Test-Path $shaders) { Remove-Item -Recurse -Force $shaders }
Copy-Item -Recurse (Join-Path $repo 'target\shader-replace') $shaders
Copy-Item (Join-Path $repo 'docs\launchers\*.bat') $dest -Force
# The bench launchers were removed with bench mode and the Series S profile (Dec 17); their flags no longer exist.
Remove-Item (Join-Path $dest '5-Bench-SeriesX-Gamepad-Xbox.bat'), (Join-Path $dest '6-Bench-SeriesS-Gamepad-Xbox.bat') -ErrorAction SilentlyContinue
Add-Content (Join-Path $dest 'builds.txt') ('{0:yyyy-MM-dd HH:mm}  {1}{2}' -f (Get-Date), $commit, $dirty)
Write-Host "experiment-bin: $commit$dirty"
