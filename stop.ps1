# Ends the game started from ..\experiment-bin. Its window gets the close button's command (WM_SYSCOMMAND,
# SC_CLOSE), which the layer turns into the title's suspend and a clean exit; a plain WM_CLOSE (taskkill
# without /F) is ignored. A game with no window of its own yet (the first start's compile), or one still
# running after 15 s, is stopped. Other larp.exe processes (the owner's own game) are left alone.
# Where Windows has address randomization off system-wide, the game is two larp.exe processes: the one
# that was started, which only waits, and the one it started again, which has the window (larp_hle::aslr).
# The window's process is closed; stopping the waiting one stops both.
# Run: pwsh -NoProfile -File stop.ps1
$exe = Join-Path (Split-Path $PSScriptRoot) 'experiment-bin\bin\larp.exe'
$games = @(Get-Process larp -ErrorAction SilentlyContinue | Where-Object Path -eq $exe)
if (-not $games) { 'experiment-bin: not running'; exit }
$ids = $games.Id
Add-Type -Namespace W -Name Stop -MemberDefinition @'
public delegate bool Each(IntPtr h, IntPtr l);
[DllImport("user32.dll")] public static extern bool EnumWindows(Each each, IntPtr l);
[DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint p);
[DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetClassName(IntPtr h, System.Text.StringBuilder s, int n);
[DllImport("user32.dll")] public static extern bool PostMessage(IntPtr h, uint m, IntPtr w, IntPtr l);
'@
$windows = [Collections.Generic.List[IntPtr]]::new()
[void][W.Stop]::EnumWindows({
    param($h, $l)
    $id = 0
    [void][W.Stop]::GetWindowThreadProcessId($h, [ref]$id)
    $class = [Text.StringBuilder]::new(64)
    [void][W.Stop]::GetClassName($h, $class, 64)
    if ($ids -contains $id -and $class.ToString() -eq 'sgaWindowClass') { $windows.Add($h) }
    $true
}, [IntPtr]::Zero)
foreach ($h in $windows) { [void][W.Stop]::PostMessage($h, 0x0112, [IntPtr]0xF060, [IntPtr]::Zero) }
$closed = [bool]$windows.Count
if ($closed) { foreach ($game in $games) { if (-not $game.WaitForExit(15000)) { $closed = $false } } }
if ($closed) {
    'experiment-bin: closed'
} else {
    $games | Where-Object { -not $_.HasExited } | Stop-Process -Force -ErrorAction SilentlyContinue
    'experiment-bin: stopped'
}
