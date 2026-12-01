# Run: powershell -File tests/test_play_scripts_stderr.ps1   (also: pwsh -File ...)
# tools/play_native.ps1 and tools/play_local.ps1 must not die on a native stderr line (git/python progress) when their output is
# redirected (*>, 2>&1) or they run as a background job (Windows PowerShell 5.1 turns such lines into terminating errors under
# $ErrorActionPreference = "Stop"), while a real failure (a throw) must still be fatal. A fake python.cmd that writes a stderr
# line stands in for the tools; -DryRun means no game, build or network is touched.
$ErrorActionPreference = "Stop"
$tools = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\tools"))
$root = Join-Path ([IO.Path]::GetTempPath()) "playstderr-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force "$root\fake", "$root\pb\build\staged-shaders" | Out-Null
Set-Content -Encoding ascii "$root\fake\python.cmd" "@echo off`r`necho [fake] native stderr line 1>&2`r`necho [fake-run] %*`r`nexit /b 0"
Set-Content -Encoding ascii "$root\pb\prebuilt.json" ('{"commit":"' + ("0" * 40) + '","built_at":"x"}')
Set-Content "$root\pb\build\staged-shaders\s.pack" "x"
Set-Content "$root\x.wgsl.pack" "x"
$oldPath = $env:PATH
function Check($ok, $msg) { if (-not $ok) { throw "FAIL: $msg" }; Write-Host "ok: $msg" }

# Returns "ok" when the script ran to the end (its output matches $marker), "fail" otherwise.
function Invoke-Case([string]$script, [string]$mode, [hashtable]$h, [string]$marker = "\[dry-run\] python ") {
    $log = Join-Path $root "$([guid]::NewGuid().ToString('N')).log"
    $text = ""
    try {
        switch ($mode) {
            "redirect" { & $script @h *> $log; $text = Get-Content -LiteralPath $log -Raw }
            "merge"    { $text = (& $script @h *>&1 | Out-String) }   # *>&1: Write-Host output (information stream) is merged too
            "job"      {
                $j = Start-Job -ArgumentList $script, $h -ScriptBlock { param($s, $x) & $s @x }
                $null = Wait-Job $j; $text = (Receive-Job $j -ErrorAction SilentlyContinue *>&1 | Out-String)
                $bad = ($j.State -ne "Completed"); Remove-Job $j -Force
                if ($bad) { return "fail" }
            }
        }
    } catch { Write-Host "ERR: $_"; return "fail" }
    if ($text -match $marker) { return "ok" } else { Write-Host $text; return "fail" }
}
try {
    $env:PATH = "$root\fake;$oldPath"
    $env:PLAYGTA6_EXE = "C:\fake\game.exe"; $env:GTA6_GAME_DIR = "C:\fake\pkg"; $env:PLAYGTA6_PREBUILT_DIR = "$root\pb"
    $native = @{ Prebuilt = $true; DryRun = $true; Name = "t"; ShaderPack = "$root\x.wgsl.pack" }
    $local = @{ Prebuilt = $true; DryRun = $true; Name = "t"; PrebuiltDir = "$root\pb" }
    # Not -Prebuilt and not a dry run: repo_update.py check and the final run_native_boot.py call (the fake python prints a marker) both write to stderr.
    $run = @{ NoBuild = $true; Name = "t"; ShaderPack = "$root\x.wgsl.pack" }
    foreach ($mode in @("redirect", "merge", "job")) {
        Check ((Invoke-Case "$tools\play_native.ps1" $mode $run "\[fake-run\] tools/run_native_boot.py") -eq "ok") "play_native (full run)/${mode}: native stderr line is not fatal"
        Check ((Invoke-Case "$tools\play_native.ps1" $mode $native) -eq "ok") "play_native/${mode}: native stderr line is not fatal"
        Check ((Invoke-Case "$tools\play_local.ps1" $mode $local) -eq "ok") "play_local/${mode}: native stderr line is not fatal"
    }
    # A real failure (throw) is still fatal under redirection.
    $env:PLAYGTA6_EXE = ""
    $r = $null
    try { & "$tools\play_native.ps1" -Prebuilt -DryRun -Exe "" -GameDir "" *> "$root\fail.log"; $r = "ran" } catch { $r = "threw" }
    Check ($r -eq "threw") "play_native: a missing -Exe is still fatal under *>"
    Write-Host "ALL PASS"
} finally {
    $env:PATH = $oldPath
    Remove-Item -Recurse -Force $root -ErrorAction SilentlyContinue
}
