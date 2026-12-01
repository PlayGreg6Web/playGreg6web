<#
.SYNOPSIS
  Build (if stale, with the Dawn native executor on) and play natively: a live window, audio out, keyboard/pad.
  Thin wrapper around tools/run_native_boot.py --play (uses the object/lift/recomp caches). At the end of every run the boot summary (tools/boot_summary.py) is printed.
.EXAMPLE
  .\tools\play_native.ps1 -MaxMs 120000
.NOTES
  Shader pack: -ShaderPack, env PLAYGTA6_NATIVE_SHADER_PACK, else the newest *.wgsl.pack under work/ (or
  env PLAYGTA6_SHADER_PACK_DIR); the pick is printed. Saves persist under %LOCALAPPDATA%\playgta6\saves;
  -Record writes your real keyboard/pad input to %LOCALAPPDATA%/playgta6/recordings/<name>.txt (-RecordFile: another
  path); replay it with run_native_boot.py --input-script <file>. -FreshSetup uses a new empty save dir so the setup screens appear. F11 toggles fullscreen. -PresentMode auto|fifo|mailbox|immediate picks the window present mode (auto: mailbox, immediate, fifo; unsupported falls back, logged); -MaxFps N caps the host present rate (0 = off, guest pacing unchanged). -ConsoleTiming honors the title's sync interval (30 fps menus). Stop: close the window or Ctrl+C;
  without -MaxMs the run lasts 2 h. -Update: if the checkout has no uncommitted tracked changes, switch to main when detached and fast-forward to origin/main (never resets; otherwise prints why and continues); every start warns when behind origin/main. See docs/PLAY_LOCALLY.md. Game files stay outside the repo.
  -Prebuilt: play the ready-made build in $env:PLAYGTA6_PREBUILT_DIR (default %LOCALAPPDATA%\playgta6\prebuilt, made by tools/update_prebuilt.ps1) with -TrustBuild; never builds, prints its source commit and how far behind origin/main it is.
  -InputScript <preset> (e.g. menu-to-ingame) plays that script first, then your real keyboard/pad takes over: at the end of the script or at your first key/pad press, whichever comes first (logged as "input: script finished, host input active"). Without it (-InputScript none, the default) only you play.
  -Keymap <file> rebinds keys/mouse (default %LOCALAPPDATA%\playgta6\keymap.ini, written on first run; see docs).
  -DataRoot <dir> (or env PLAYGTA6_DATA_ROOT) keeps every %LOCALAPPDATA%\playgta6 folder (caches, saves, prebuilt, runs, recordings,
  screenshots, dawn-cache, ...) under <dir> with the same subfolder names; individual overrides still win. tools\move_data_root.ps1 moves existing data.
  -BcpackTables <file>: your own BCPack table file (default $env:PLAYGTA6_BCPACK_TABLES); without it BCPack textures fail E_NOTIMPL. The layout is checked first (tools/check_bcpack_tables.py), the harness logs "BCPack tables: ..." at startup. The repo never ships or creates the file: docs/BCPACK.md "How to enable".
  -BrowserProfile: playgta6_boot --browser-profile (env PG6_BROWSER_PROFILE=1 does the same): every knob that serves a Chrome Wasm64 ceiling at its browser-fitting value in one switch (table: runtime/guest/browser_profile.h); knobs you set yourself (-ExtraArgs, env) win; the boot report's browser_profile block lists the effective values. Off by default.
  -SkipShader <hash[]>: each hash becomes its own --skip-shader (the native executor skips every draw/dispatch of that shader). -SafeSkips adds the built-in list of known GPU-hang shaders ($SafeSkipShaders in this script). -ExtraArgs <string[]>: further playgta6_boot options, appended verbatim after `--`.
.EXAMPLE
  .\tools\play_native.ps1 -Prebuilt -ShaderPack work\x.wgsl.pack -SafeSkips
#>
param(
    [string]$Exe = $env:PLAYGTA6_EXE,
    [string]$GameDir = $env:GTA6_GAME_DIR,
    [string]$ShaderPack = $env:PLAYGTA6_NATIVE_SHADER_PACK,
    [string]$SaveDir = "",
    [ValidateSet("none", "start-screen", "menu-flow", "menu-flow-2", "menu-flow-3", "menu-flow-4", "menu-to-ingame")]
    [string]$InputScript = "none",
    [string]$BuildDir = "work/native-boot",
    [string]$Name = "",
    [int]$MaxMs = 7200000,
    [ValidateSet("auto", "fifo", "mailbox", "immediate")]
    [string]$PresentMode = "auto",
    [ValidateSet("", "pro-audio", "audio", "off")]
    [string]$AudioMmcss = "",
    [int]$MaxFps = 0,
    [switch]$ConsoleTiming,
    [switch]$BrowserProfile,
    [switch]$FreshSetup,
    [switch]$Record,
    [string]$RecordFile = "",
    [string]$Keymap = "",
    [string]$BcpackTables = $env:PLAYGTA6_BCPACK_TABLES,
    [switch]$NoBuild,
    [switch]$TrustBuild,
    [switch]$NoBootLock,
    [switch]$Update,
    [switch]$Prebuilt,
    [string]$DataRoot = "",
    [switch]$Prewarm,
    [object[]]$SkipShader = @(),
    [switch]$SafeSkips,
    [string[]]$ExtraArgs = @(),
    [switch]$DryRun,
    [switch]$Help
)
# Windows PowerShell 5.1 turns every native stderr line (git/python progress, the boot log) into a terminating error under "Stop"
# when the output is redirected (*>, 2>&1) or the script runs as a job. Native calls here are checked via $LASTEXITCODE, so do not
# stop on stderr; cmdlets that must fail loudly carry -ErrorAction Stop and checks use throw.
$ErrorActionPreference = "Continue"
# Shaders whose draws hang the GPU; -SafeSkips skips them. Temporary: delete this list once the translator fix
# (#2435) lands. Kept in one place so the hashes are not copied into docs or shell history.
# Minimal set (two 1200 s boots, same build and pack): skipping only 0x1d5ef96dc60f41ea ran the full 1200 s without a
# device loss; with no skips the title hit DXGI_ERROR_DEVICE_HUNG and the in-flight record's oldest incomplete submit
# held 0x1d5ef96dc60f41ea (and none of the other 3 formerly skipped hashes; they only sat in newer submits).
# 0x694fe11e60e62233 launches 0 workgroups (clamped x=0), so skipping it did nothing.
$SafeSkipShaders = @("0x1d5ef96dc60f41ea")
if ($Help) {
    @"
play_native.ps1: build (if stale) and play natively.
  Setup once (new PowerShell window after): PLAYGTA6_EXE, GTA6_GAME_DIR, PLAYGTA6_NATIVE_SHADER_PACK
  Play:     .\tools\play_native.ps1 -Update
  -Update        fast-forward to origin/main first (never discards local changes)
  -FreshSetup    empty save dir so the setup screens appear
  -PresentMode   auto|fifo|mailbox|immediate     -MaxFps N  (0 = off)
  -AudioMmcss    pro-audio|audio|off  (WASAPI render thread MMCSS class; A/B for audio-on fps drops)
  -ConsoleTiming honor the title's sync interval (menus at the console's 30 fps instead of 60)
  -BrowserProfile every knob that serves a Chrome Wasm64 ceiling at its browser-fitting value (runtime/guest/browser_profile.h; your own flags/env win; report: browser_profile)
  -InputScript   menu-to-ingame (and the other presets): scripted menus first, then your keyboard/pad takes over (default none)
  -Record        save real input to %LOCALAPPDATA%\playgta6\recordings   -Keymap <file>  rebind keys
  -BcpackTables <file>  your own BCPack table file (default env PLAYGTA6_BCPACK_TABLES); without it BCPack textures fail E_NOTIMPL. Docs: docs/BCPACK.md
  -Prebuilt      play the ready-made build (no compile; refresh it with tools\update_prebuilt.ps1)
  -DataRoot DIR  keep all per-user data (caches, saves, prebuilt, ...) under DIR (env PLAYGTA6_DATA_ROOT; tools\move_data_root.ps1)
  -Prewarm       before playing: compile the pack's recorded pipelines into the play run's Dawn cache (pg6_native_exec --prewarm-only --title <exe name>; fails unless an earlier run recorded them). Docs: docs/PLAY_LOCALLY.md "Pipeline prewarm"
  -SkipShader h1,h2  skip these shader hashes (one --skip-shader each; quote them: '0x...')
  -SafeSkips     skip the known GPU-hang shader (until the translator fix #2435 lands)
  -ExtraArgs a,b  further playgta6_boot options, appended after `--` (e.g. -ExtraArgs '--overlay'); with -File a lone "--opt,v1,v2" or "--opt v1" string is split into args
  -NoBuild / -TrustBuild / -DryRun / -Name <run>
  -NoBootLock    do not take the machine-wide boot lock (one boot at a time per PC; docs/PLAY_LOCALLY.md)
  Keys: WASD stick, Enter/Space A, Backspace B, Tab View, Esc Menu, F11 fullscreen, F12 screenshot (PNG).
  Mouse look: keymap.ini [mouse] look = on; F8 releases/re-captures the cursor, a click re-captures.
  Window hotkeys (rebind in keymap.ini [hotkeys]; duplicates are a load error): fullscreen F11, screenshot F12,
  mouse_release F8, overlay F3; --show-target only: target_mip Ctrl+F7, target_layer Ctrl+F8, target_prev Ctrl+F9, target_next Ctrl+F10.
  Docs: docs/PLAY_LOCALLY.md
"@ | Write-Host
    exit 0
}
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "data_root.ps1")
Set-Pg6DataRoot $DataRoot
if ($Prebuilt) {
    if ($Update) { throw "-Prebuilt never rebuilds or updates; run tools\update_prebuilt.ps1 to refresh the build." }
    $pdir = if ($env:PLAYGTA6_PREBUILT_DIR) { $env:PLAYGTA6_PREBUILT_DIR } else { Get-Pg6DataDir "prebuilt" }
    $pjson = Join-Path $pdir "prebuilt.json"
    if (-not (Test-Path -LiteralPath $pjson)) { throw "No prebuilt build at $pdir (prebuilt.json missing). Create it with tools\update_prebuilt.ps1." }
    $BuildDir = $pdir; $TrustBuild = $true
    $pc = (Get-Content -LiteralPath $pjson -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop).commit
    $behind = "unknown"
    try {
        # A dry run only prints the plan: no network and no write into the shared repo (a stalled fetch hung the dry-run tests).
        if (-not $DryRun) { & git -C $repo fetch --quiet origin main 2>$null }
        $n = (& git -C $repo rev-list --count "$pc..origin/main" 2>$null)
        if ($LASTEXITCODE -eq 0 -and "$n" -match '^\d+$') { $behind = $n }
    } catch { }
    Write-Host "[prebuilt] $pdir built from $pc ($behind commits behind origin/main). Refresh: .\tools\update_prebuilt.ps1"
    $RunsDir = if (Get-Pg6DataDir "runs") { Get-Pg6DataDir "runs\$(Split-Path -Leaf ([IO.Path]::GetFullPath($pdir)))" } else { "$([IO.Path]::GetFullPath($pdir).TrimEnd('\/'))-runs" }
    Write-Host "[prebuilt] runs go to $RunsDir (the prebuilt itself is never written)"
    try { & python (Join-Path $PSScriptRoot "prebuilt_dawn.py") describe --prebuilt $pdir } catch { }  # "Dawn: patched (...)" / stock, if recorded
    if ($DryRun) { Write-Host "[dry-run] python tools/prebuilt_stale.py --prebuilt $pdir --repo $repo" }
    try { & python (Join-Path $PSScriptRoot "prebuilt_stale.py") --prebuilt $pdir --repo $repo } catch { }
}
if ($Update) { & python (Join-Path $PSScriptRoot "repo_update.py") update --repo $repo }
if (-not $Prebuilt) { & python (Join-Path $PSScriptRoot "repo_update.py") check --repo $repo }
if (-not $Exe -or -not $GameDir) { throw "Pass -Exe and -GameDir (or set PLAYGTA6_EXE / GTA6_GAME_DIR)." }
if ($ShaderPack -and -not (Test-Path -LiteralPath $ShaderPack)) { throw "Shader pack not found: $ShaderPack" }
if ($BcpackTables) {
    if (-not (Test-Path -LiteralPath $BcpackTables -PathType Leaf)) { throw "BCPack tables file not found: $BcpackTables (-BcpackTables / PLAYGTA6_BCPACK_TABLES; see docs/BCPACK.md)" }
    $BcpackTables = (Resolve-Path -LiteralPath $BcpackTables -ErrorAction Stop).Path
    & python (Join-Path $PSScriptRoot "check_bcpack_tables.py") $BcpackTables
    if ($LASTEXITCODE -ne 0) { throw "BCPack tables file $BcpackTables failed the layout check (see above and docs/BCPACK.md)." }
}
# `powershell -File ... -ExtraArgs 'a','b'` hands the script the single string "a,b" (only -Command builds the array):
# a lone string is split at whitespace (quotes group) and at a comma after an option name or before the next --option,
# so `--screenshot-at,600,1200` becomes `--screenshot-at` `600,1200`. A real array is passed through verbatim.
if (@($ExtraArgs).Count -eq 1 -and "$($ExtraArgs[0])" -match '\s|["'']|^-{1,2}[A-Za-z][\w-]*,|,--') {
    $split = @()
    foreach ($m in [regex]::Matches("$($ExtraArgs[0])", '(?:"[^"]*"|''[^'']*''|[^\s"''])+')) {
        $t = $m.Value -replace '"([^"]*)"', '$1' -replace "'([^']*)'", '$1'
        while ($t -match '^(-{1,2}[A-Za-z][\w-]*),(.+)$') { $split += $Matches[1]; $t = $Matches[2] }
        $split += @($t -split ',(?=--)')
    }
    $ExtraArgs = $split
}
if ($Prewarm) {
    # A normal run records the title's pipelines next to the Dawn cache; this compiles them into the cache before
    # the game starts, so the first minutes of play do not wait on pipeline compiles.
    if (-not $ShaderPack) { throw "-Prewarm needs -ShaderPack (or PLAYGTA6_NATIVE_SHADER_PACK): the pipeline file is keyed by the pack." }
    $pg6exec = Get-ChildItem -LiteralPath $BuildDir -Recurse -Filter "pg6_native_exec.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $pg6exec) {
        $hb = Join-Path $BuildDir "program\native\harness-build\runtime"
        if ($Prebuilt -or -not (Test-Path -LiteralPath $hb)) { throw "-Prewarm: pg6_native_exec.exe not found under $BuildDir. Build it: cmake --build <harness-build>\runtime --config Release --target pg6_native_exec" }
        if ($DryRun) { Write-Host "[dry-run] cmake --build $hb --config Release --target pg6_native_exec" }
        else {
            & python (Join-Path $PSScriptRoot "build_yield.py") run -- cmake --build $hb --config Release --target pg6_native_exec
            if ($LASTEXITCODE -ne 0) { throw "-Prewarm: building pg6_native_exec failed." }
            $pg6exec = Get-ChildItem -LiteralPath $BuildDir -Recurse -Filter "pg6_native_exec.exe" -ErrorAction Stop | Select-Object -First 1
        }
    }
    # Same cache the play run will use: run_native_boot.py hands the harness `--name <exe file name>` (the Dawn cache title) and the
    # harness's `--dawn-cache` / `--pipeline-replay` come from -ExtraArgs, so read all three from the same places.
    function Get-ExtraArg([string]$opt) {
        $a = @($ExtraArgs | ForEach-Object { "$_" })
        for ($i = $a.Count - 2; $i -ge 0; $i--) { if ($a[$i] -eq $opt) { return $a[$i + 1] } }   # the last one wins, as in the harness
        return $null
    }
    $title = Get-ExtraArg "--name"
    if (-not $title) { $title = Split-Path -Leaf $Exe }
    $dawnCache = Get-ExtraArg "--dawn-cache"
    if ($dawnCache -eq "off") { throw "-Prewarm: -ExtraArgs has '--dawn-cache off', so the play run has no Dawn cache to warm." }
    if (-not $dawnCache) {
        $dawnCache = Get-Pg6DataDir "dawn-cache"
        if (-not $dawnCache) { throw "-Prewarm: LOCALAPPDATA and PLAYGTA6_DATA_ROOT are not set; pass -ExtraArgs '--dawn-cache','<dir>' (the same dir for the play run)." }
    }
    $replayFile = Get-ExtraArg "--pipeline-replay"
    if ($replayFile -eq "off") { throw "-Prewarm: -ExtraArgs has '--pipeline-replay off', so nothing is recorded to prewarm from." }
    $safe = $title -replace '[^A-Za-z0-9_-]', '_'   # BlobCache::sanitize: 48 chars at most, "x" when empty
    if ($safe.Length -gt 48) { $safe = $safe.Substring(0, 48) }
    if (-not $safe) { $safe = "x" }
    $titleDir = Join-Path $dawnCache $safe
    $recorded = if ($replayFile) { Test-Path -LiteralPath $replayFile -PathType Leaf }
                else { [bool](Get-ChildItem -LiteralPath $titleDir -Filter "pipeline-replay-*.pg6r" -ErrorAction SilentlyContinue | Select-Object -First 1) }
    if (-not $recorded) {
        throw "-Prewarm: no recorded pipelines for title '$title' ($(if ($replayFile) { $replayFile } else { Join-Path $titleDir 'pipeline-replay-<pack id>.pg6r' })). Play once normally first (without -Prewarm) so the run records them, then use -Prewarm."
    }
    $prewarmArgs = @("--prewarm-only", "--pack", $ShaderPack, "--title", $title, "--dawn-cache", $dawnCache)
    if ($replayFile) { $prewarmArgs += @("--pipeline-replay", $replayFile) }
    if ($DryRun) { Write-Host "[dry-run] pg6_native_exec $($prewarmArgs -join ' ')" }
    else {
        Write-Host "[prewarm] pg6_native_exec $($prewarmArgs -join ' ')"
        & $pg6exec.FullName @prewarmArgs
        if ($LASTEXITCODE -ne 0) { Write-Warning "[prewarm] exited $LASTEXITCODE; playing without it" }
    }
}
if (-not $Name) { $Name = "play-native-" + (Get-Date -Format "yyyyMMdd-HHmmss") }
$preset = if ($InputScript -eq "none") { "long" } else { $InputScript }
$argv = @("tools/run_native_boot.py", "--preset", $preset, "--name", $Name, "--play",
          "--exe", $Exe, "--game-dir", $GameDir, "--build-dir", $BuildDir,
          "--max-ms", $MaxMs, "--watchdog-ms", ($MaxMs + 30000))
# Without -ShaderPack run_native_boot.py picks one (env var, then the newest *.wgsl.pack under work/) and prints it.
if ($ShaderPack) { $argv += @("--shader-pack", $ShaderPack) }
if ($Record -or $RecordFile) { $argv += "--record-input"; if ($RecordFile) { $argv += $RecordFile } }
if ($Keymap) { $argv += @("--keymap", $Keymap) }
if ($BcpackTables) { $argv += @("--bcpack-tables", $BcpackTables) }
if ($PresentMode -ne "auto") { $argv += @("--present-mode", $PresentMode) }
if ($AudioMmcss) { $argv += @("--audio-mmcss", $AudioMmcss) }
if ($ConsoleTiming) { $argv += @("--present-interval", "honor") }
if ($MaxFps -gt 0) { $argv += @("--max-fps", $MaxFps) }
if ($BrowserProfile) { $argv += "--browser-profile" }
if ($FreshSetup) { $argv += "--fresh-setup" }
if ($NoBuild) { $argv += "--no-build" }
if ($TrustBuild) { $argv += "--trust-build" }
if ($NoBootLock) { $argv += "--no-boot-lock" }
if ($SaveDir) { $argv += @("--save-dir", $SaveDir) }
# An unquoted 0x... arrives as a number (negative when the high bit is set): format numbers back as 16 hex digits.
$skips = @()
foreach ($h in (@($SkipShader) + $(if ($SafeSkips) { $SafeSkipShaders } else { @() }))) {
    $t = if ($h -is [long] -or $h -is [int] -or $h -is [uint64]) { "0x{0:x16}" -f $h } else { "$h".Trim().ToLowerInvariant() }
    if ($t -notmatch '^(0x)?[0-9a-f]{1,16}$') { throw "-SkipShader: '$h' is not a shader hash (0x plus up to 16 hex digits)." }
    if ($skips -notcontains $t) { $skips += $t }
}
$tail = @()
foreach ($h in $skips) { $tail += @("--skip-shader", $h) }
$tail += $ExtraArgs
if ($tail.Count) { $argv += "--"; $argv += $tail }
$inputPlan = if ($InputScript -eq "none") { "host input (keyboard/pad) only" } else { "script $InputScript first, then host input (keyboard/pad) takes over at its end or at your first key/pad press" }
Write-Host "[play] input: $inputPlan"
if ($DryRun) {
    if ($Prebuilt) { Write-Host "[dry-run] run dir: $(Join-Path $RunsDir $Name)" }
    Write-Host "[dry-run] build dir: $BuildDir; run name: $Name; input script: $InputScript (preset $preset); shader pack: $(if ($ShaderPack) { $ShaderPack } else { '(auto-picked by run_native_boot.py)' })"
    Write-Host "[dry-run] python $($argv -join ' ')"
    exit 0
}
Push-Location $repo
try { & python @argv; exit $LASTEXITCODE } finally { Pop-Location }
