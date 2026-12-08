# Run: powershell -File tests/test_build_shader_pack_stderr.ps1   (also: pwsh -File ...)
# tools/build_shader_pack.ps1 must not die on a native stderr line (python/node progress, e.g. wgsl_pack_meta.cjs "2000/N") after
# the pack is written when its output is redirected (*>, 2>&1) (Windows PowerShell 5.1 turns such
# lines into terminating errors under $ErrorActionPreference = "Stop"), while a real failure (non-zero exit of a step) must stay
# fatal. Fake python.cmd/node.cmd write a stderr line and stand in for the tools; no game data, cargo or build is touched.
$ErrorActionPreference = "Stop"
$tools = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\tools"))
$root = Join-Path ([IO.Path]::GetTempPath()) "packstderr-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force "$root\fake", "$root\dump" | Out-Null
Set-Content -Encoding ascii "$root\fake\python.cmd" "@echo off`r`necho [fake] python stderr line 1>&2`r`nexit /b 0"
Set-Content -Encoding ascii "$root\fake\node.cmd" "@echo off`r`necho   2000/4500 (0 s) 1>&2`r`necho [fake-node] %*`r`nexit /b %FAKE_NODE_EXIT%"
$oldPath = $env:PATH
function Check($ok, $msg) { if (-not $ok) { throw "FAIL: $msg" }; Write-Host "ok: $msg" }

# Returns the combined text and whether the script finished ("done" marker) without throwing.
function Invoke-Case([string]$mode, [string]$out) {
    $script = "$tools\build_shader_pack.ps1"
    $h = @{ Dump = "$root\dump"; OutDir = $out; NoSampleTypeHints = $true; NoStorageFormatHints = $true }
    $log = Join-Path $root "$([guid]::NewGuid().ToString('N')).log"
    $ok = $true; $text = ""
    try {
        switch ($mode) {
            "redirect" { & $script @h *> $log; $text = Get-Content -LiteralPath $log -Raw }
            "merge"    { $text = (& $script @h *>&1 | Out-String) }
        }
    } catch { $text = "$_"; $ok = $false }
    return [pscustomobject]@{ Ok = ($ok -and $text -match "\[pack\] done:"); Text = $text }
}
try {
    $env:PATH = "$root\fake;$oldPath"
    $env:FAKE_NODE_EXIT = "0"
    $n = 0
    foreach ($mode in @("redirect", "merge")) {
        $n++
        $r = Invoke-Case $mode "$root\out$n"
        if (-not $r.Ok) { Write-Host $r.Text }
        Check $r.Ok "build_shader_pack/${mode}: native stderr lines (python, node) are not fatal"
        Check ($r.Text -match "\[fake-node\] --no-warnings .*wgsl_pack_meta\.cjs write --pack ") "build_shader_pack/${mode}: the wgslmeta step ran"
    }
    # A real failure (non-zero exit of the metadata step) is still fatal.
    $env:FAKE_NODE_EXIT = "3"
    $r = Invoke-Case "redirect" "$root\outfail"
    Check ((-not $r.Ok) -and $r.Text -match "wgsl_pack_meta write failed \(exit 3\)") "build_shader_pack: a failing wgsl_pack_meta step is still fatal under *>"
    Write-Host "ALL PASS"
} finally {
    $env:PATH = $oldPath
    $env:FAKE_NODE_EXIT = $null
    Remove-Item -Recurse -Force $root -ErrorAction SilentlyContinue
}
