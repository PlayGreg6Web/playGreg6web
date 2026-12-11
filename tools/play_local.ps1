<#
.SYNOPSIS
  Build (if stale) and watch the browser build in a headed Chrome, locally.
  Thin wrapper around tools/run_browser_boot.py (local COOP/COEP server + Chrome with its own profile).
.EXAMPLE
  .\tools\play_local.ps1 -Exe D:\game\game.exe -GameDir D:\game\package
.NOTES
  Stop: close the Chrome window or press Ctrl+C here; the server stops with this script.
  At the end it prints the one-line Stopped/Crashed verdict (tools/stop_message.py) from the run's boot-report.json; on a crash send that run dir (docs/WHEN_IT_CRASHES.md).
  -Prebuilt: play the build made by tools/update_prebuilt.ps1 -Web (dir: -PrebuiltDir, else $env:PLAYGTA6_PREBUILT_WEB_DIR, else <data root>\prebuilt-web (-DataRoot / $env:PLAYGTA6_DATA_ROOT), else %LOCALAPPDATA%\playgta6\prebuilt-web; -BuildDir is ignored). Never builds (-TrustBuild semantics); prints its source commit and how far behind origin/main it is. When -ShaderPack is omitted and $env:PLAYGTA6_NATIVE_SHADER_PACK points at a valid WGPK v2 pack + .reflect.json, -Prebuilt serves that full pack (the browser auto-streams packs > 64 MiB via HTTP Range); otherwise it falls back to the staged v1 subset.
  -LowRam / -NoLowRam: force 16 GB low-RAM browser mode ON/OFF (bounded pthread pool=4 & build/link jobs, ramProfile=low; 100% lossless). Auto-enabled when host RAM <= 20 GB unless -NoLowRam is passed. V8 Wasm lazy memory-saver flags (--wasm-lazy-compilation --wasm-lazy-validation) are ON by default for all Chrome runs regardless of -NoLowRam (keeping dynamic TurboFan tier-up active for hot functions); pass -WasmNoTierUp to opt in to Liftoff-only --no-wasm-tier-up on <= 20 GB RAM hosts, or -NoWasmMemorySaver / -EagerWasmTierUp to opt out for benchmarking.
  -BinkSkip: dev boots skip Bink2 decoding (forwards --bink-skip, boot option bink_skip): the title sees every video finished at once (ROADMAP B4).
  -SkipShader <hash[]>: each hash becomes its own --skip-shader (appended as ?skipShaders=... to quarantine draws/dispatches). -SafeSkips forwards --safe-skips (?safeSkips=1, known GPU-hang shader 0x1d5ef96dc60f41ea).
  -PipelineDump <dir>: pipeline dump directory (or $env:PLAYGTA6_PIPELINE_DUMP, else auto-detected work/pipeline_dump_*) used to auto-repack stale/unstamped shader packs via tools/build_shader_pack.ps1 before launch.
  -FromReport <path[]>: one or more browser diagnostic reports (`playgta6-diagnostic-report*.json`), `boot-report.json`, `boot.log`, or run dirs forwarded to tools/build_shader_pack.ps1 -FromReport for fast delta shader repacks.
  -ForceRebuild: bypass automatic `--reuse-side-modules` incremental runtime relink and forward `--rebuild` to run_browser_boot.py.
  -SkipShaderRepack / -AllowStale: bypass automatic shader repacking (and pass --allow-stale to run_browser_boot.py -> serve_local.py; the browser HUD displays an amber STALE BUILD badge).
  -BcpackTables <file>: user-supplied BCPack .pg6bcpak table file (priority: -BcpackTables > $env:PLAYGTA6_BCPACK_TABLES > .env > local-data/bcpack.pg6bcpak; validated via tools/bcpack_browser_config.py; see docs/BCPACK.md).
  -Update: if the checkout has no uncommitted tracked changes, switch to main when detached and fast-forward to origin/main (never resets; otherwise prints why and continues). Every start warns when behind origin/main.
  See docs/PLAY_LOCALLY.md. Game files stay outside the repo.
#>
param(
    [string]$Exe = $env:PLAYGTA6_EXE,
    [string]$GameDir = $env:GTA6_GAME_DIR,
    [int]$Port = 8141,
    [string]$BuildDir = "work/browser-boot",
    [string]$Chrome = $env:CHROME_PATH,
    [ValidateSet("none", "start-screen", "menu-flow", "calibration-skip", "intro-watch", "legal-notices", "chrome-menu-flow", "chrome-menu-flow-2", "chrome-menu-flow-4", "chrome-menu-flow-5", "chrome-full-boot", "menu-to-ingame", "chrome-to-ingame")]
    [string]$InputScript = "calibration-skip",
    [string]$ShaderPack = $env:PLAYGTA6_SHADER_PACK,
    [string]$BcpackTables = "",
    [string]$PipelineDump = $env:PLAYGTA6_PIPELINE_DUMP,
    [string[]]$FromReport = @(),
    [string]$Name = "",
    [int]$DurationS = 7200,
    [switch]$NoBuild,
    [switch]$TrustBuild,
    [switch]$ForceRebuild,
    [switch]$Prebuilt,
    [string]$PrebuiltDir = $env:PLAYGTA6_PREBUILT_WEB_DIR,
    [switch]$LowRam,
    [switch]$NoLowRam,
    [switch]$NoWasmMemorySaver,
    [switch]$EagerWasmTierUp,
    [switch]$WasmNoTierUp,
    [int]$PthreadPoolSize = 0,
    [object[]]$SkipShader = @(),
    [switch]$SafeSkips,
    [switch]$BinkSkip,
    [switch]$SkipShaderRepack,
    [switch]$AllowStale,
    [switch]$Update,
    [string]$DataRoot = "",
    [switch]$DryRun
)
# Windows PowerShell 5.1 turns every native stderr line (git/python progress, the boot log) into a terminating error under "Stop"
# when the output is redirected (*>, 2>&1) or the script runs as a job. Native calls here are checked via $LASTEXITCODE, so do not
# stop on stderr; cmdlets that must fail loudly carry -ErrorAction Stop and checks use throw.
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
$dataRootPs1 = Join-Path $PSScriptRoot "data_root.ps1"
if (Test-Path -LiteralPath $dataRootPs1 -PathType Leaf) {
    . $dataRootPs1
    Set-Pg6DataRoot $DataRoot
}
if ($ForceRebuild -and ($NoBuild -or $TrustBuild -or $Prebuilt)) {
    throw "-ForceRebuild cannot be combined with -NoBuild, -TrustBuild, or -Prebuilt."
}
$resolvedFromReports = @()
foreach ($entry in @($FromReport)) {
    if ([string]::IsNullOrWhiteSpace($entry)) { continue }
    $items = if (Test-Path -LiteralPath $entry) { @($entry) } else { @($entry -split ",") }
    foreach ($part in $items) {
        $trimmed = $part.Trim()
        if (-not $trimmed) { continue }
        if (-not (Test-Path -LiteralPath $trimmed)) {
            throw "-FromReport input not found: $trimmed"
        }
        $full = [System.IO.Path]::GetFullPath($trimmed)
        if ($resolvedFromReports -notcontains $full) { $resolvedFromReports += $full }
    }
}
if ($resolvedFromReports.Count -gt 0 -and ($Prebuilt -or $SkipShaderRepack)) {
    throw "-FromReport cannot be combined with -Prebuilt or -SkipShaderRepack."
}
function Find-DefaultShaderPack([string]$RepoRoot) {
    $packsRoot = Join-Path $RepoRoot "work/shader-packs"
    if (Test-Path -LiteralPath $packsRoot -PathType Container) {
        $mergedCandidates = @(Get-ChildItem -LiteralPath $packsRoot -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            $p = Join-Path $_.FullName "merged.wgsl.pack"
            if (Test-Path -LiteralPath $p -PathType Leaf) { Get-Item -LiteralPath $p }
        } | Sort-Object -Property LastWriteTimeUtc, FullName -Descending)
        if ($mergedCandidates.Count -gt 0) { return $mergedCandidates[0].FullName }
    }
    $workMerged = Join-Path $RepoRoot "work/merged.wgsl.pack"
    if (Test-Path -LiteralPath $workMerged -PathType Leaf) { return $workMerged }
    return ""
}
function Resolve-WasmObjCache([string]$RepoRoot, [string]$ResolvedBuildDir) {
    $envCache = $env:PLAYGTA6_WASM_CACHE
    if ($envCache -and ($envCache.Trim().ToLowerInvariant() -in @("0", "off", "no"))) {
        return (Join-Path $ResolvedBuildDir "wasm_obj_cache")
    }
    $cacheRootPy = Join-Path $RepoRoot "tools/cache_root.py"
    if (Test-Path -LiteralPath $cacheRootPy -PathType Leaf) {
        $pyOut = (& python -c "import sys; sys.path.insert(0, sys.argv[1]); import cache_root; print(cache_root.wasm_cache())" (Join-Path $RepoRoot "tools") 2>$null) | Select-Object -Last 1
        $global:LASTEXITCODE = 0
        if ($pyOut -and $pyOut.Trim()) { return $pyOut.Trim() }
    }
    return (Join-Path $ResolvedBuildDir "wasm_obj_cache")
}
function Resolve-EmcmakeCommand([string]$RepoRoot) {
    $cmd = Get-Command emcmake -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    if ($env:EMSDK) {
        foreach ($leaf in @("emcmake.bat", "emcmake.py", "emcmake")) {
            $cand = Join-Path $env:EMSDK "upstream\emscripten\$leaf"
            if (Test-Path -LiteralPath $cand -PathType Leaf) { return $cand }
        }
    }
    $locatorPy = Join-Path $RepoRoot "tools/emsdk_locator.py"
    if (Test-Path -LiteralPath $locatorPy -PathType Leaf) {
        $emDir = (& python -c "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; import emsdk_locator; c = emsdk_locator.select_work_emsdk(Path(sys.argv[2])); print(c[0] if c else '')" (Join-Path $RepoRoot "tools") $RepoRoot 2>$null) | Select-Object -Last 1
        $global:LASTEXITCODE = 0
        if ($emDir -and $emDir.Trim()) {
            foreach ($leaf in @("emcmake.bat", "emcmake.py", "emcmake")) {
                $cand = Join-Path $emDir.Trim() $leaf
                if (Test-Path -LiteralPath $cand -PathType Leaf) { return $cand }
            }
        }
    }
    return "emcmake"
}
$LowRamThresholdGb = 20.0
function Get-HostRamGb {
    if ($env:PLAYGTA6_HOST_RAM_GB) {
        $parsed = 0.0
        if ([double]::TryParse($env:PLAYGTA6_HOST_RAM_GB, [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$parsed) -and $parsed -gt 0) {
            return [math]::Round($parsed, 2)
        }
    }
    try {
        Add-Type -AssemblyName Microsoft.VisualBasic -ErrorAction Stop
        $bytes = (New-Object Microsoft.VisualBasic.Devices.ComputerInfo).TotalPhysicalMemory
        if ($bytes -gt 0) { return [math]::Round($bytes / 1GB, 2) }
    } catch { }
    try {
        $cs = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
        if ($cs -and $cs.TotalPhysicalMemory -gt 0) { return [math]::Round($cs.TotalPhysicalMemory / 1GB, 2) }
    } catch { }
    return $null
}
if ($LowRam -and $NoLowRam) { throw "-LowRam and -NoLowRam are exclusive." }
if ($WasmNoTierUp -and ($NoWasmMemorySaver -or $EagerWasmTierUp)) {
    throw "-WasmNoTierUp cannot be combined with -NoWasmMemorySaver or -EagerWasmTierUp."
}
$effectiveLowRam = $false
$lowRamReason = ""
if ($LowRam) {
    $effectiveLowRam = $true
    $lowRamReason = "explicit -LowRam"
} elseif (-not $NoLowRam) {
    $hostRamGb = Get-HostRamGb
    if ($null -ne $hostRamGb -and $hostRamGb -le $LowRamThresholdGb) {
        $effectiveLowRam = $true
        $lowRamReason = "auto-detected $hostRamGb GB host RAM <= 20 GB"
    }
}
if ($Update) { & python (Join-Path $PSScriptRoot "repo_update.py") update --repo $repo }
& python (Join-Path $PSScriptRoot "repo_update.py") check --repo $repo
$useFullPackStageDir = $false
if ($Prebuilt) {
    if (-not $PrebuiltDir) { $PrebuiltDir = Get-Pg6DataDir "prebuilt-web" }
    $PrebuiltDir = [System.IO.Path]::GetFullPath($PrebuiltDir)
    if (-not (Test-Path -LiteralPath (Join-Path $PrebuiltDir "prebuilt.json"))) {
        throw "No prebuilt build in $PrebuiltDir. Create it with: .\tools\update_prebuilt.ps1 -Web"
    }
    $TrustBuild = $true
    $RunsDir = if (Get-Pg6DataDir "runs") { Get-Pg6DataDir "runs\$(Split-Path -Leaf $PrebuiltDir)" } else { "$($PrebuiltDir.TrimEnd('\/'))-runs" }
    Write-Host "[prebuilt] runs go to $RunsDir (the prebuilt itself is never written)"
    & python (Join-Path $PSScriptRoot "prebuilt_web.py") info --prebuilt $PrebuiltDir --repo $repo
    if ($DryRun) { Write-Host "[dry-run] python tools/prebuilt_stale.py --prebuilt $PrebuiltDir --repo $repo --web" }
    try { & python (Join-Path $PSScriptRoot "prebuilt_stale.py") --prebuilt $PrebuiltDir --repo $repo --web } catch { }
    # Full std pack (WGPK v2, auto HTTP Range streamed > 64 MiB); the staged v1 subset is the fallback.
    if (-not $ShaderPack -and $env:PLAYGTA6_NATIVE_SHADER_PACK) {
        $found = (& python (Join-Path $PSScriptRoot "prebuilt_web.py") stream-pack --env "$env:PLAYGTA6_NATIVE_SHADER_PACK") | Select-Object -Last 1
        if ($LASTEXITCODE -eq 0 -and $found) {
            $ShaderPack = $found
            $useFullPackStageDir = $true
            Write-Host "Using the full shader pack $ShaderPack (WGPK v2, auto HTTP Range streaming > 64 MiB)."
        }
    }
    if (-not $ShaderPack) {
        $staged = Get-ChildItem -LiteralPath (Join-Path $PrebuiltDir "build\staged-shaders") -Filter *.pack -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($staged) { $ShaderPack = $staged.FullName }
    }
}
if ($PthreadPoolSize -lt 0) { throw "-PthreadPoolSize must be >= 1." }
if ($effectiveLowRam -and -not $ShaderPack -and $env:PLAYGTA6_NATIVE_SHADER_PACK) {
    try {
        $found = (& python (Join-Path $PSScriptRoot "prebuilt_web.py") stream-pack --env "$env:PLAYGTA6_NATIVE_SHADER_PACK") | Select-Object -Last 1
        if ($LASTEXITCODE -eq 0 -and $found) {
            $ShaderPack = $found
            $useFullPackStageDir = $true
            Write-Host "Using the full shader pack $ShaderPack (WGPK v2, auto HTTP Range streaming > 64 MiB)."
        }
    } catch { }
}
if (-not $Exe -or -not $GameDir) { throw "Pass -Exe and -GameDir (or set PLAYGTA6_EXE / GTA6_GAME_DIR)." }
$resolvedBcpackTables = ""
$bcpackHelper = Join-Path $PSScriptRoot "bcpack_browser_config.py"
if (Test-Path -LiteralPath $bcpackHelper -PathType Leaf) {
    $bcArgs = @($bcpackHelper, "--repo", $repo, "--print-path")
    if ($BcpackTables) { $bcArgs += @("--bcpack-tables", $BcpackTables) }
    $bcOut = (& python @bcArgs) | Select-Object -Last 1
    if ($LASTEXITCODE -ne 0) {
        throw "Invalid -BcpackTables file (see error above and docs/BCPACK.md)."
    }
    $global:LASTEXITCODE = 0
    if ($bcOut -and $bcOut.Trim()) { $resolvedBcpackTables = $bcOut.Trim() }
} elseif ($BcpackTables) {
    if (-not (Test-Path -LiteralPath $BcpackTables -PathType Leaf)) {
        throw "BCPack tables file not found: $(Split-Path -Leaf $BcpackTables)"
    }
    $resolvedBcpackTables = (Resolve-Path -LiteralPath $BcpackTables -ErrorAction Stop).Path
}
if (-not $ShaderPack) {
    $defaultPack = Find-DefaultShaderPack $repo
    if ($defaultPack) { $ShaderPack = $defaultPack }
}
if (-not $ShaderPack -or -not (Test-Path -LiteralPath $ShaderPack)) {
    $msg = "No shader pack found (without one the page stays on its loading artwork). Build one:`n" +
           "  .\tools\build_shader_pack.ps1 -Dump <pipeline-dump-dir>`n" +
           "then pass -ShaderPack <file> or set PLAYGTA6_SHADER_PACK (newest work/shader-packs/*/merged.wgsl.pack or work/merged.wgsl.pack is picked up automatically)."
    if ($DryRun) { Write-Warning $msg } else { throw $msg }
}
if ($ShaderPack -and (Test-Path -LiteralPath $ShaderPack -PathType Leaf) -and -not $SkipShaderRepack -and -not $Prebuilt -and ((-not $AllowStale) -or $resolvedFromReports.Count -gt 0)) {
    $stampJsonRaw = & python (Join-Path $PSScriptRoot "artifact_stamps.py") check-shader-stamp --pack $ShaderPack --repo $repo --json
    $global:LASTEXITCODE = 0
    $stampCheck = $null
    if ($stampJsonRaw) {
        try { $stampCheck = ($stampJsonRaw -join "`n") | ConvertFrom-Json } catch { $stampCheck = $null }
    }
    $isStalePack = [bool]($stampCheck -and $stampCheck.stale)
    $needShaderRepack = $isStalePack -or ($resolvedFromReports.Count -gt 0)
    if ($needShaderRepack) {
        $resolvedDump = ""
        if ($PipelineDump) {
            if (-not (Test-Path -LiteralPath $PipelineDump -PathType Container)) {
                throw "Shader repack requested ($(if ($isStalePack) { $stampCheck.warning } else { '-FromReport' })), and -PipelineDump directory was not found: $PipelineDump"
            }
            $resolvedDump = [System.IO.Path]::GetFullPath($PipelineDump)
        } elseif ($stampCheck -and $stampCheck.autoPipelineDump -and (Test-Path -LiteralPath $stampCheck.autoPipelineDump -PathType Container)) {
            $resolvedDump = [System.IO.Path]::GetFullPath($stampCheck.autoPipelineDump)
        } else {
            $why = if ($isStalePack) { "Stale or unstamped shader pack detected: $($stampCheck.warning)" } else { "Delta shader repack requested via -FromReport" }
            throw ("$why`n" +
                   "Cannot auto-repack because no pipeline dump directory was found (checked -PipelineDump, PLAYGTA6_PIPELINE_DUMP, and work/pipeline_dump_*).`n" +
                   "Fix: pass -PipelineDump <dir> (or set PLAYGTA6_PIPELINE_DUMP), run .\tools\build_shader_pack.ps1 -Dump <dir>, " +
                   "or bypass explicitly with -SkipShaderRepack or -AllowStale.")
        }
        $shortSha = (& git -C $repo rev-parse --short=8 HEAD 2>$null)
        if ($shortSha) { $shortSha = ($shortSha | Select-Object -First 1).Trim() } else { $shortSha = "repack" }
        $repackOutDir = Join-Path $repo "work/shader-packs/$shortSha"
        $rn = 1
        while (Test-Path -LiteralPath $repackOutDir) { $rn++; $repackOutDir = Join-Path $repo "work/shader-packs/$shortSha-$rn" }
        $repackOutDir = [System.IO.Path]::GetFullPath($repackOutDir)
        $repackedPack = Join-Path $repackOutDir "merged.wgsl.pack"
        $packParams = @{
            Dump      = $resolvedDump
            OutDir    = $repackOutDir
            MergeWith = @($ShaderPack)
        }
        if ($resolvedFromReports.Count -gt 0) {
            $packParams["FromReport"] = $resolvedFromReports
        }
        if ($DryRun) {
            $packParams["DryRun"] = $true
        }
        $deltaLabel = if ($resolvedFromReports.Count -gt 0) { " [delta -FromReport: $($resolvedFromReports.Count) input(s)]" } else { "" }
        if ($DryRun) {
            if ($isStalePack) { Write-Host "[dry-run] stale shader pack detected ($($stampCheck.warning))" }
            else { Write-Host "[dry-run] delta shader repack requested via -FromReport ($($resolvedFromReports.Count) input(s))" }
            Write-Host "[dry-run] auto-repacking with pipeline dump $resolvedDump$deltaLabel -> $repackedPack"
            & (Join-Path $PSScriptRoot "build_shader_pack.ps1") @packParams
            if ($LASTEXITCODE -ne 0) { throw "build_shader_pack.ps1 -DryRun failed (exit $LASTEXITCODE)" }
            $ShaderPack = $repackedPack
        } else {
            if ($isStalePack) { Write-Host "[shader-repack] stale shader pack detected ($($stampCheck.warning))" }
            else { Write-Host "[shader-repack] delta shader repack requested via -FromReport ($($resolvedFromReports.Count) input(s))" }
            Write-Host "[shader-repack] auto-repacking with pipeline dump $resolvedDump (merging with $ShaderPack)$deltaLabel -> $repackedPack"
            $repackSw = [System.Diagnostics.Stopwatch]::StartNew()
            & (Join-Path $PSScriptRoot "build_shader_pack.ps1") @packParams
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $repackedPack -PathType Leaf)) {
                throw "Auto-repack via tools/build_shader_pack.ps1 failed (exit $LASTEXITCODE)."
            }
            $repackSw.Stop()
            Write-Host ("[shader-repack] finished in {0:F1}s (delta={1}) -> {2}" -f $repackSw.Elapsed.TotalSeconds, $(if ($resolvedFromReports.Count -gt 0) { "yes" } else { "no" }), $repackedPack)
            $ShaderPack = $repackedPack
        }
    }
} elseif ($ShaderPack -and ($SkipShaderRepack -or $AllowStale)) {
    Write-Host "[shader-repack] skipped ($(if ($AllowStale) { '-AllowStale' } else { '-SkipShaderRepack' })): forwarding --allow-stale to run_browser_boot.py -> serve_local.py"
}
if (-not $NoBuild -and -not $TrustBuild -and -not (Get-Command emcc -ErrorAction SilentlyContinue) -and -not $env:EMSDK) {
    & python (Join-Path $PSScriptRoot "emsdk_locator.py")
    if ($LASTEXITCODE -ne 0) {
        $m = "No Emscripten found (emcc not on PATH, EMSDK unset, no work/**/emsdk). Fix: git clone https://github.com/emscripten-core/emsdk work/emsdk; cd work/emsdk; .\emsdk install 7.0.1; .\emsdk activate 7.0.1 (or activate an existing emsdk in this shell)."
        if ($DryRun) { Write-Warning $m } else { throw $m }
    }
}
$resolvedBuildDir = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $repo $BuildDir }
$outDir = Join-Path $repo "web/dist"
$bootDir = Join-Path $repo "work/recomp_build"
$guestManifest = Join-Path $outDir "guest_manifest.json"
$programManifest = Join-Path $bootDir "program-manifest.json"
if (-not $Prebuilt -and -not $NoBuild -and -not $TrustBuild -and -not $ForceRebuild -and
    (Test-Path -LiteralPath $guestManifest -PathType Leaf) -and
    (Test-Path -LiteralPath $programManifest -PathType Leaf)) {
    $wasmStampRaw = & python (Join-Path $PSScriptRoot "artifact_stamps.py") check-wasm-stamp --out-dir $outDir --repo $repo --json
    $global:LASTEXITCODE = 0
    $wasmCheck = $null
    if ($wasmStampRaw) {
        try { $wasmCheck = ($wasmStampRaw -join "`n") | ConvertFrom-Json } catch { $wasmCheck = $null }
    }
    if ($wasmCheck -and $wasmCheck.stages -and $wasmCheck.stages.recomp -and $wasmCheck.stages.recomp.status -eq "stale") {
        Write-Host "[wasm-relink] recomp/ changed ($($wasmCheck.warning)); delegating full lift + link to run_browser_boot.py"
    } elseif ($wasmCheck -and $wasmCheck.stale) {
        $runtimePicDir = Join-Path $resolvedBuildDir "runtime-pic"
        $runtimeLib = Join-Path $runtimePicDir "libplaygta6_core.a"
        $wasmObjCache = Resolve-WasmObjCache $repo $resolvedBuildDir
        $buildJobs = if ($effectiveLowRam) { 2 } else { [Math]::Max(1, [Environment]::ProcessorCount) }
        $wasmOptRaw = if ($env:PLAYGTA6_WASM_OPT) { $env:PLAYGTA6_WASM_OPT.Trim().TrimStart("-") } else { "" }
        $wasmOpt = if ($wasmOptRaw -cin @("O0", "O1", "O2", "O3", "Os", "Oz")) { $wasmOptRaw } else { "O1" }
        $effectiveLinkJobs = if ($effectiveLowRam) { 1 } else { $null }
        $effectivePthreadPool = if ($PthreadPoolSize -gt 0) { $PthreadPoolSize } elseif ($effectiveLowRam) { 4 } else { $null }
        $cmakeCache = Join-Path $runtimePicDir "CMakeCache.txt"
        $needCmakeConfigure = -not (Test-Path -LiteralPath $cmakeCache -PathType Leaf)
        $guestWasmArgs = @(
            "tools/build_guest_wasm.py",
            $bootDir,
            "--out-dir", $outDir,
            "--cache-dir", $wasmObjCache,
            "--runtime-lib", $runtimeLib,
            "--jobs", "$buildJobs",
            "--opt", $wasmOpt,
            "--opt-module", "bink2scarlett=O3",
            "--link-guest-boot",
            "--browser-boot-exports",
            "--split-modules", "2",
            "--split-strategy", "capped",
            "--proxy-to-pthread",
            "--strip",
            "--no-link-opt",
            "--reuse-side-modules"
        )
        if ($null -ne $effectiveLinkJobs) { $guestWasmArgs += @("--link-jobs", "$effectiveLinkJobs") }
        if ($null -ne $effectivePthreadPool) { $guestWasmArgs += @("--pthread-pool-size", "$effectivePthreadPool") }
        $cmakeCfgArgs = @(
            "cmake", "-S", (Join-Path $repo "runtime"), "-B", $runtimePicDir,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CXX_FLAGS=-sMEMORY64=1 -pthread -fPIC",
            "-DCMAKE_C_FLAGS=-sMEMORY64=1 -pthread -fPIC"
        )
        $cmakeBuildArgs = @("--build", $runtimePicDir, "--target", "playgta6_core", "--parallel", "$buildJobs")
        if ($DryRun) {
            Write-Host "[dry-run] incremental runtime relink (--reuse-side-modules; web/dist/guest_manifest.json present)"
            if ($needCmakeConfigure) {
                Write-Host "[dry-run] emcmake $($cmakeCfgArgs -join ' ')"
            }
            Write-Host "[dry-run] cmake $($cmakeBuildArgs -join ' ')"
            Write-Host "[dry-run] python $($guestWasmArgs -join ' ')"
        } else {
            Write-Host "[wasm-relink] incremental runtime relink (--reuse-side-modules; web/dist/guest_manifest.json present)"
            $totalSw = [System.Diagnostics.Stopwatch]::StartNew()
            $cmakeSw = [System.Diagnostics.Stopwatch]::StartNew()
            Push-Location $repo
            try {
                if ($needCmakeConfigure) {
                    $emcmakeCmd = Resolve-EmcmakeCommand $repo
                    if ($emcmakeCmd.ToLowerInvariant().EndsWith(".py")) {
                        & python $emcmakeCmd @cmakeCfgArgs
                    } else {
                        & $emcmakeCmd @cmakeCfgArgs
                    }
                    if ($LASTEXITCODE -ne 0) { throw "Incremental runtime CMake configure failed (exit $LASTEXITCODE)." }
                }
                & cmake @cmakeBuildArgs
                if ($LASTEXITCODE -ne 0) { throw "Incremental runtime_lib build failed (exit $LASTEXITCODE)." }
                $cmakeSw.Stop()
                $linkSw = [System.Diagnostics.Stopwatch]::StartNew()
                & python @guestWasmArgs
                if ($LASTEXITCODE -ne 0) { throw "Incremental build_guest_wasm.py --reuse-side-modules failed (exit $LASTEXITCODE)." }
                $linkSw.Stop()
                $totalSw.Stop()
                Write-Host ("[wasm-relink] finished in {0:F1}s (runtime_lib={1:F1}s, link={2:F1}s)" -f $totalSw.Elapsed.TotalSeconds, $cmakeSw.Elapsed.TotalSeconds, $linkSw.Elapsed.TotalSeconds)
            } finally { Pop-Location }
        }
    }
}
if (-not $Name) { $Name = "play-local-" + (Get-Date -Format "yyyyMMdd-HHmmss") }
$argv = @("tools/run_browser_boot.py", "--preset", "long", "--name", $Name, "--headed",
          "--exe", $Exe, "--game-dir", $GameDir, "--port", $Port, "--build-dir", $BuildDir,
          "--duration-s", $DurationS, "--report-to-log")
if ($Chrome) { $argv += @("--chrome", $Chrome) }
if ($ShaderPack) { $argv += @("--shader-pack", $ShaderPack) }
if ($resolvedBcpackTables) { $argv += @("--bcpack-tables", $resolvedBcpackTables) }
if ($InputScript -and $InputScript -ne "none") { $argv += @("--input-script", $InputScript) }
if ($useFullPackStageDir) {
    $stageDir = if ($Prebuilt) { Join-Path $PrebuiltDir "build\staged-shaders-stream" } else { Join-Path $repo "work\staged-shaders-stream" }
    $argv += @("--shader-stage-dir", $stageDir)
}
if ($effectiveLowRam) {
    $argv += "--low-ram"
    Write-Host "[low-ram] enabled ($lowRamReason): forwarding --low-ram to run_browser_boot.py (100% lossless; opt out with -NoLowRam)"
} elseif ($NoLowRam) {
    $argv += "--no-low-ram"
}
if ($NoWasmMemorySaver -or $EagerWasmTierUp) {
    $argv += "--no-wasm-memory-saver"
}
if ($WasmNoTierUp) {
    $argv += "--wasm-no-tier-up"
}
if ($PthreadPoolSize -gt 0) {
    $argv += @("--pthread-pool-size", $PthreadPoolSize)
}
# An unquoted 0x... arrives as a number (negative when the high bit is set): format numbers back as 16 hex digits.
$skips = @()
foreach ($h in @($SkipShader)) {
    if ($h -is [long] -or $h -is [int] -or $h -is [uint64]) {
        $t = "0x{0:x16}" -f $h
        if ($skips -notcontains $t) { $skips += $t }
    } else {
        foreach ($part in ("$h" -split ",")) {
            $t = $part.Trim().ToLowerInvariant()
            if (-not $t) { continue }
            if ($t -notmatch '^(0x)?[0-9a-f]{1,16}$') {
                throw "-SkipShader: '$part' is not a shader hash (0x plus up to 16 hex digits)."
            }
            if ($skips -notcontains $t) { $skips += $t }
        }
    }
}
if ($SafeSkips) {
    $argv += "--safe-skips"
}
if ($BinkSkip) { $argv += "--bink-skip" }
foreach ($h in $skips) {
    $argv += @("--skip-shader", $h)
}
if ($Prebuilt) {
    $argv[$argv.IndexOf("--build-dir") + 1] = (Join-Path $PrebuiltDir "build")
    $argv += @("--boot-dir", (Join-Path $PrebuiltDir "boot"), "--out-dir", (Join-Path $PrebuiltDir "web\dist"), "--web-dir", (Join-Path $PrebuiltDir "web"))
}
if ($NoBuild) { $argv += "--no-build" }
if ($TrustBuild) { $argv += "--trust-build" }
if ($ForceRebuild) { $argv += "--rebuild" }
if ($AllowStale -or $SkipShaderRepack) { $argv += "--allow-stale" }
if ($DryRun) {
    if ($Prebuilt) { Write-Host "[dry-run] run dir: $(Join-Path $RunsDir $Name)" }
    Write-Host "[dry-run] build dir: $BuildDir; run name: $Name; input script: $InputScript; shader pack: $(if ($ShaderPack) { $ShaderPack } else { '(none)' })"
    Write-Host "[dry-run] python $($argv -join ' ')"
    exit 0
}
Write-Host "Serving on http://127.0.0.1:$Port/ ; stop with Ctrl+C or by closing Chrome (run lasts up to $DurationS s)."
Push-Location $repo
try { & python @argv; exit $LASTEXITCODE } finally { Pop-Location }
