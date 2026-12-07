<#
.SYNOPSIS
  Rebuild the ready-to-play native build and swap it in atomically, only when the build succeeded.
  The build goes into a temp dir next to the target (using the object/lift/recomp caches); the previous
  playable copy is renamed aside and only deleted after the new one is in place, so a failed build never
  breaks it. Writes prebuilt.json (source commit) into the build. Play it with: .\tools\play_native.ps1 -Prebuilt
  With -Web: the same for the browser build (tools/play_local.ps1 -Prebuilt); dir -Dir, else $env:PLAYGTA6_PREBUILT_WEB_DIR,
  else <data root>\prebuilt-web (-DataRoot / $env:PLAYGTA6_DATA_ROOT), else %LOCALAPPDATA%\playgta6\prebuilt-web. Also needs a shader pack: -ShaderPack, else derived from the std pack (-StdPack / PLAYGTA6_NATIVE_SHADER_PACK, tools/subset_wgsl_pack.py), else PLAYGTA6_SHADER_PACK; and emsdk;
  reuses the lift cache and the previous object cache. -Jobs N caps the parallel build jobs of the browser build (default: CPU count).
  Smoke gate (native): after the build, one headless ~75 s menu-flow boot (--live-executor, no window) runs from the new copy; it is
  swapped in only if it reached presents > 0 and ended on no fault or a known hard stop (tools/prebuilt_smoke.py). Otherwise the old
  prebuilt stays, the new one is left as <dir>.new, and the stop line and run dir are printed. -SkipSmoke opts out; -DryRun prints the plan.
  Dawn (native): builds the PATCHED Dawn (third_party/dawn/*.patch, ~17% faster heavy frames) when the Windows SDK 10.0.26100+ is available
  (PLAYGTA6_WINSDK_DIR, the folder tools/fetch_winsdk_nuget.py makes, or a system install); if it is missing it offers to fetch it
  (-FetchWinSdk: without asking). No SDK / fetch declined -> stock Dawn, logged. -StockDawn forces stock. The choice is recorded as
  "dawn" in prebuilt.json and build-info.json. CI and default developer builds are unchanged (they never call this script).
.EXAMPLE
  .\tools\update_prebuilt.ps1            # builds the checked-out commit
  .\tools\update_prebuilt.ps1 -Dir H:\pg6-play
.NOTES
  Target: -Dir, else $env:PLAYGTA6_PREBUILT_DIR, else <data root>\prebuilt (-DataRoot / $env:PLAYGTA6_DATA_ROOT), else %LOCALAPPDATA%\playgta6\prebuilt. Needs PLAYGTA6_EXE and GTA6_GAME_DIR
  (or -Exe/-GameDir); the shader pack is only needed at play time. Intermediates not needed to run are removed.
#>
param(
    [string]$Dir = $env:PLAYGTA6_PREBUILT_DIR,
    [string]$Exe = $env:PLAYGTA6_EXE,
    [string]$GameDir = $env:GTA6_GAME_DIR,
    [switch]$Web,
    [string]$ShaderPack = $env:PLAYGTA6_SHADER_PACK,
    [string]$StdPack = $env:PLAYGTA6_NATIVE_SHADER_PACK,
    [switch]$SkipSmoke,
    [switch]$StockDawn,
    [switch]$FetchWinSdk,
    [int]$Jobs = 0,
    [string]$DataRoot = "",
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "data_root.ps1")
Set-Pg6DataRoot $DataRoot
. (Join-Path $PSScriptRoot "prebuilt_swap.ps1")  # Invoke-Native (stderr-safe native calls) and Invoke-PrebuiltSwap
if ($Web) {
    # Windows PowerShell 5.1 turns any native stderr line (python progress such as "[plan] ...") into a terminating error under "Stop";
    # every native call below is checked via $LASTEXITCODE, so do not stop on stderr.
    $ErrorActionPreference = "Continue"
    $PrebuiltDir = if ($PSBoundParameters.ContainsKey("Dir")) { $Dir } else { $env:PLAYGTA6_PREBUILT_WEB_DIR }
    if (-not $PrebuiltDir) { $PrebuiltDir = Get-Pg6DataDir "prebuilt-web" }
    if (-not $Exe -or -not $GameDir) { throw "Pass -Exe and -GameDir (or set PLAYGTA6_EXE / GTA6_GAME_DIR)." }
    # Browser pack: explicit -ShaderPack wins. Else derive one from the full native (std) pack: same stages, v1 (a pack
    # over 64 MiB is Range-streamed, not held in memory), per-shader cap 4 MiB (the runtime's compile cap), total cap the
    # v1 u32 limit, stages of the PLAYGTA6_SHADER_PACK pack kept first. Cached in work/web-pack/ (rebuilt when the std pack changes).
    if (-not $PSBoundParameters.ContainsKey("ShaderPack") -and $StdPack -and (Test-Path -LiteralPath $StdPack)) {
        $outDir = Join-Path $repo "work/web-pack"
        New-Item -ItemType Directory -Force -Path $outDir | Out-Null
        $derived = Join-Path $outDir "splash.wgsl.pack"
        $stamp = "$derived.src"
        $srcInfo = (Get-Item -LiteralPath $StdPack)
        $srcKey = "$($srcInfo.FullName)|$($srcInfo.Length)|$($srcInfo.LastWriteTimeUtc.Ticks)"
        if (-not (Test-Path -LiteralPath $derived) -or -not (Test-Path -LiteralPath $stamp) -or (Get-Content -LiteralPath $stamp -Raw).Trim() -ne $srcKey) {
            $subsetArgs = @((Join-Path $PSScriptRoot "subset_wgsl_pack.py"), $StdPack, "--out", $derived)
            if ($ShaderPack -and (Test-Path -LiteralPath $ShaderPack)) { $subsetArgs += @("--priority-pack", $ShaderPack) }
            Invoke-Native python @subsetArgs
            if ($LASTEXITCODE -ne 0) { throw "subset_wgsl_pack failed" }
            Set-Content -LiteralPath $stamp -Value $srcKey
        }
        $ShaderPack = $derived
    }
    if (-not $ShaderPack) {
        $default = Join-Path $repo "work/splash.wgsl.pack"
        if (Test-Path -LiteralPath $default) { $ShaderPack = $default }
    }
    if (-not $ShaderPack -or -not (Test-Path -LiteralPath $ShaderPack)) { throw "No shader pack: pass -ShaderPack, or set PLAYGTA6_NATIVE_SHADER_PACK (std pack; a browser pack is derived) / PLAYGTA6_SHADER_PACK." }
    if (-not (Get-Command emcc -ErrorAction SilentlyContinue) -and -not $env:EMSDK) {
        Invoke-Native python (Join-Path $PSScriptRoot "emsdk_locator.py")
        if ($LASTEXITCODE -ne 0) { throw "No Emscripten found (emcc not on PATH, EMSDK unset, no work/**/emsdk)." }
    }
    if (-not (Get-Command emcmake -ErrorAction SilentlyContinue) -and $env:EMSDK) {
        $env:PATH = (Join-Path $env:EMSDK "upstream\emscripten") + [System.IO.Path]::PathSeparator + $env:PATH
    }
    $target = [System.IO.Path]::GetFullPath($PrebuiltDir)
    $tmp = "$target.new"
    if ($DryRun) {
        Write-Host "[dry-run] web prebuilt: $target (build in $tmp, swap on success; no headless smoke boot for the browser build)"
        return
    }
    if (Test-Path -LiteralPath $tmp) { Remove-Item -Recurse -Force -LiteralPath $tmp -ErrorAction Stop }
    $seed = @()
    if (Test-Path -LiteralPath $target) { $seed = @("--seed-from", $target) }
    Invoke-Native python (Join-Path $PSScriptRoot "prebuilt_web.py") prepare --repo $repo --dest $tmp @seed
    if ($LASTEXITCODE -ne 0) { throw "prepare failed" }
    $jobsArgs = @(); if ($Jobs -gt 0) { $jobsArgs = @("--jobs", "$Jobs") }  # cap parallel compile/link jobs (default: CPU count)
    Push-Location $repo
    try {
        Invoke-Native python tools/run_browser_boot.py --build-only --exe $Exe --game-dir $GameDir --shader-pack $ShaderPack @jobsArgs `
            --build-dir (Join-Path $tmp "build") --boot-dir (Join-Path $tmp "boot") `
            --out-dir (Join-Path $tmp "web\dist") --web-dir (Join-Path $tmp "web")
        if ($LASTEXITCODE -ne 0) { throw "build failed (existing prebuilt left untouched; partial build in $tmp)" }
    } finally { Pop-Location }
    $stagedPack = Join-Path $tmp "build\staged-shaders\splash.wgsl.pack"
    if (-not (Test-Path -LiteralPath $stagedPack)) { $stagedPack = Join-Path $tmp "build\staged-shaders\$(Split-Path -Leaf $ShaderPack)" }
    if (-not (Test-Path -LiteralPath $stagedPack)) { $stagedPack = $ShaderPack }
    Invoke-Native python (Join-Path $PSScriptRoot "prebuilt_web.py") stamp --repo $repo --dest $tmp --shader-pack $stagedPack
    if ($LASTEXITCODE -ne 0) { throw "stamp failed" }
    Invoke-Native python (Join-Path $PSScriptRoot "prebuilt_web.py") swap --new $tmp --target $target
    if ($LASTEXITCODE -ne 0) { throw "swap failed" }
    Invoke-Native python (Join-Path $PSScriptRoot "prebuilt_web.py") info --prebuilt $target --repo $repo
    return
}
if (-not $Dir) { $Dir = Get-Pg6DataDir "prebuilt" }
if (-not $Exe -or -not $GameDir) { throw "Pass -Exe and -GameDir (or set PLAYGTA6_EXE / GTA6_GAME_DIR)." }
$Dir = [IO.Path]::GetFullPath($Dir)
$tmp = "$Dir.new"; $old = "$Dir.old"
# Dawn: patched when the Windows SDK 10.0.26100+ is there (tools/prebuilt_dawn.py decides), else stock with the reason logged.
$dawnFile = Join-Path ([IO.Path]::GetTempPath()) "pg6-dawn-$([guid]::NewGuid().ToString('N')).json"
function Resolve-Dawn {
    $a = @(); if ($StockDawn) { $a += "--stock-dawn" }
    Invoke-Native python (Join-Path $PSScriptRoot "prebuilt_dawn.py") resolve --repo $repo @a --out $dawnFile
    if ($LASTEXITCODE -ne 0) { throw "prebuilt_dawn.py resolve failed" }
    Get-Content -Raw -LiteralPath $dawnFile | ConvertFrom-Json
}
$dawn = Resolve-Dawn
if ($dawn.fetch_needed -and -not $DryRun) {
    $go = [bool]$FetchWinSdk
    if (-not $go -and [Environment]::UserInteractive -and -not [Console]::IsInputRedirected) {
        $ans = Read-Host "[prebuilt] Patched Dawn needs the Windows SDK 10.0.26100 (not found). Download it (~2.5 GB) into $($dawn.fetch_dir)? [Y/n]"
        $go = ($ans -notmatch '^\s*n')
    }
    if ($go) {
        Invoke-Native python (Join-Path $PSScriptRoot "fetch_winsdk_nuget.py") $dawn.fetch_dir
        if ($LASTEXITCODE -eq 0) { $dawn = Resolve-Dawn } else { Write-Host "[prebuilt] WARNING: fetching the Windows SDK failed (exit $LASTEXITCODE)." }
    }
}
if ($dawn.mode -eq "patched") {
    Write-Host "[prebuilt] Dawn: PATCHED ($($dawn.reason); $(@($dawn.patches).Count) patches). The first patched Dawn build takes a while (cached afterwards)."
} elseif ($StockDawn) {
    Write-Host "[prebuilt] Dawn: stock (-StockDawn)."
} else {
    Write-Host "[prebuilt] WARNING: building STOCK Dawn (heavy frames ~17% slower than patched): $($dawn.reason). Patched Dawn: python tools/fetch_winsdk_nuget.py $($dawn.fetch_dir) (or rerun with -FetchWinSdk); -StockDawn silences this."
}
if ($DryRun) {
    Write-Host "[dry-run] dawn: $($dawn.mode) ($($dawn.reason))$(if ($dawn.fetch_needed) { '; a real run would offer to fetch the SDK (-FetchWinSdk: without asking)' })$(if (@($dawn.cmake_args_add).Count) { "; adds to PLAYGTA6_CMAKE_ARGS: $(@($dawn.cmake_args_add) -join ' ')" })$(if ($dawn.winsdk_dir) { "; PLAYGTA6_WINSDK_DIR=$($dawn.winsdk_dir)" })"
    Remove-Item -LiteralPath $dawnFile -ErrorAction SilentlyContinue
}
if ($DryRun) {
    Write-Host "[dry-run] native prebuilt: $Dir (build in $tmp, old copy kept as $old until the swap succeeded)"
    Write-Host "[dry-run] smoke gate: $(if ($SkipSmoke) { 'skipped (-SkipSmoke)' } else { "python tools/run_native_boot.py --preset menu-flow --name prebuilt-smoke-<yyyyMMdd-HHmmss>-<commit> --live-executor --trust-build --build-dir $tmp --runs-dir $tmp-smoke-runs$(if ($StdPack) { " --shader-pack $StdPack" }) --max-ms 75000; then python tools/prebuilt_smoke.py <run dir> --expect-name <that name> (only that runs report is read); keeps the last 3 smoke runs" })"
    exit 0
}
# Same as the -Web branch: Windows PowerShell 5.1 turns any native stderr line into a terminating error under "Stop" when the output is
# redirected (*>, 2>&1) or the script runs as a background job. Every native call below is checked via $LASTEXITCODE; cmdlets that must
# fail loudly carry -ErrorAction Stop.
$ErrorActionPreference = "Continue"
if (Test-Path -LiteralPath $tmp) { Remove-Item -Recurse -Force -LiteralPath $tmp -ErrorAction Stop }
if (Test-Path -LiteralPath $old) { Remove-Item -Recurse -Force -LiteralPath $old -ErrorAction Stop }
$parent = Split-Path -Parent $Dir
if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent -ErrorAction Stop | Out-Null }
$commit = (& git -C $repo rev-parse HEAD).Trim()
$dirty = [bool](& git -C $repo status --porcelain --untracked-files=no)
$savedCmakeArgs = $env:PLAYGTA6_CMAKE_ARGS; $savedSdk = $env:PLAYGTA6_WINSDK_DIR
if (@($dawn.cmake_args_add).Count) { $env:PLAYGTA6_CMAKE_ARGS = ((@($savedCmakeArgs) + @($dawn.cmake_args_add)) | Where-Object { $_ }) -join " " }
if ($dawn.winsdk_dir) { $env:PLAYGTA6_WINSDK_DIR = $dawn.winsdk_dir }
Push-Location $repo
try {
    Invoke-Native python tools/run_native_boot.py --preset long --name prebuilt-build --play --build-only `
        --exe $Exe --game-dir $GameDir --build-dir $tmp
    if ($LASTEXITCODE -ne 0) { throw "Build failed (exit $LASTEXITCODE); the existing prebuilt copy is untouched.$(if ($dawn.mode -eq 'patched') { ' If the patched Dawn build is the problem, retry with -StockDawn.' })" }
} catch {
    if (Test-Path -LiteralPath $tmp) { Remove-Item -Recurse -Force -LiteralPath $tmp -ErrorAction Continue }
    throw
} finally { Pop-Location; $env:PLAYGTA6_CMAKE_ARGS = $savedCmakeArgs; $env:PLAYGTA6_WINSDK_DIR = $savedSdk }
@{ commit = $commit; dirty = $dirty; built_utc = (Get-Date).ToUniversalTime().ToString("o") } |
    ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath (Join-Path $tmp "prebuilt.json") -ErrorAction Stop
Invoke-Native python (Join-Path $PSScriptRoot "prebuilt_dawn.py") stamp --resolution $dawnFile --dir $tmp  # "dawn" in prebuilt.json + build-info.json
if ($LASTEXITCODE -ne 0) { throw "recording the Dawn choice failed" }
Remove-Item -LiteralPath $dawnFile -ErrorAction SilentlyContinue
if (-not $SkipSmoke) {
    $smokeName = "prebuilt-smoke-$((Get-Date).ToString('yyyyMMdd-HHmmss'))-$($commit.Substring(0, 9))"  # unique per gate run: never reuse (or read) an older run's dir
    $smokeRuns = "$tmp-smoke-runs"  # outside the prebuilt (it is read-only for the runners)
    $smokeRun = Join-Path $smokeRuns $smokeName
    Write-Host "[prebuilt] smoke boot from $tmp (headless, ~75 s)..."
    $smokePack = @(); if ($StdPack -and (Test-Path -LiteralPath $StdPack)) { $smokePack = @("--shader-pack", $StdPack) }  # PLAYGTA6_NATIVE_SHADER_PACK
    $eap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    Push-Location $repo
    try {
        Invoke-Native python tools/run_native_boot.py --preset menu-flow --name $smokeName --live-executor --trust-build `
            --exe $Exe --game-dir $GameDir --build-dir $tmp --runs-dir $smokeRuns @smokePack --max-ms 75000 --watchdog-ms 105000
        Invoke-Native python (Join-Path $PSScriptRoot "prebuilt_smoke.py") $smokeRun --expect-name $smokeName
        $smokeOk = ($LASTEXITCODE -eq 0)
    } finally { Pop-Location; $ErrorActionPreference = $eap }
    Invoke-Native python (Join-Path $PSScriptRoot "prebuilt_smoke.py") --prune $smokeRuns --keep 3  # only inside the smoke-runs dir, never a prebuilt
    if (-not $smokeOk) {
        Write-Host "[prebuilt] smoke boot FAILED: the existing prebuilt at $Dir is kept; the new build is left at $tmp (run dir: $smokeRun). Use -SkipSmoke to swap anyway."
        exit 3
    }
}
# drop what is not needed to run (per-run outputs and object/IR intermediates)
foreach ($n in @("runs", "program\native\harness-build", "program\native\bin\playgta6_boot.pdb")) { $p = Join-Path $tmp $n; if (Test-Path -LiteralPath $p) { Remove-Item -Recurse -Force -LiteralPath $p -ErrorAction Stop } }
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path -like "$Dir\*" })
if ($busy) {
    Write-Host "[prebuilt] $Dir is in use (pid $($busy.Id -join ',')); new build kept at $tmp. Close the game, then: Rename-Item '$Dir' '$(Split-Path -Leaf $old)'; Rename-Item '$tmp' '$(Split-Path -Leaf $Dir)'; Remove-Item -Recurse -Force '$old'"
    exit 2
}
Invoke-PrebuiltSwap -Dir $Dir -Tmp $tmp -Old $old
Write-Host "[prebuilt] updated $Dir from $commit. Play: `$env:PLAYGTA6_PREBUILT_DIR='$Dir'; .\tools\play_native.ps1 -Prebuilt"
