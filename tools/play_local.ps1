<#
.SYNOPSIS
  Build (if stale) and watch the browser build in a headed Chrome, locally.
  Thin wrapper around tools/run_browser_boot.py (local COOP/COEP server + Chrome with its own profile).
.EXAMPLE
  .\tools\play_local.ps1 -Exe D:\game\game.exe -GameDir D:\game\package
.NOTES
  Stop: close the Chrome window or press Ctrl+C here; the server stops with this script.
  At the end it prints the one-line Stopped/Crashed verdict (tools/stop_message.py) from the run's boot-report.json; on a crash send that run dir (docs/WHEN_IT_CRASHES.md).
  -Prebuilt: play the build made by tools/update_prebuilt.ps1 -Web (dir: -PrebuiltDir, else $env:PLAYGTA6_PREBUILT_WEB_DIR, else <data root>\prebuilt-web (-DataRoot / $env:PLAYGTA6_DATA_ROOT), else %LOCALAPPDATA%\playgta6\prebuilt-web; -BuildDir is ignored). Never builds (-TrustBuild semantics); prints its source commit and how far behind origin/main it is.
  -StreamShaders [-StreamPack file]: serve the FULL std pack (WGPK v2 + .reflect.json; -StreamPack, else $env:PLAYGTA6_NATIVE_SHADER_PACK) with HTTP Range and open the page with ?streamShaders=1 (staged by hard link into a separate dir). With -Prebuilt this is the default when that pack exists; -NoStreamShaders forces the staged v1 subset.
  -LowRam / -NoLowRam: force 16 GB low-RAM browser mode ON/OFF (V8 lazy/no-tier-up Wasm flags, bounded pthread pool=4 & build/link jobs, Range-streamed v2 shaders when available, ramProfile=low; 100% lossless). Auto-enabled when host RAM <= 20 GB unless -NoLowRam is passed.
  -SkipShader <hash[]>: each hash becomes its own --skip-shader (appended as ?skipShaders=... to quarantine draws/dispatches). -SafeSkips forwards --safe-skips (?safeSkips=1, known GPU-hang shader 0x1d5ef96dc60f41ea).
  -PipelineDump <dir>: pipeline dump directory (or $env:PLAYGTA6_PIPELINE_DUMP, else auto-detected work/pipeline_dump_*) used to auto-repack stale/unstamped shader packs via tools/build_shader_pack.ps1 before launch.
  -SkipShaderRepack / -AllowStale: bypass automatic shader repacking (and pass --allow-stale to run_browser_boot.py -> serve_local.py; the browser HUD displays an amber STALE BUILD badge).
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
    [string]$PipelineDump = $env:PLAYGTA6_PIPELINE_DUMP,
    [string]$Name = "",
    [int]$DurationS = 7200,
    [switch]$NoBuild,
    [switch]$TrustBuild,
    [switch]$Prebuilt,
    [switch]$StreamShaders,
    [switch]$NoStreamShaders,
    [string]$StreamPack = $env:PLAYGTA6_NATIVE_SHADER_PACK,
    [string]$PrebuiltDir = $env:PLAYGTA6_PREBUILT_WEB_DIR,
    [switch]$LowRam,
    [switch]$NoLowRam,
    [int]$PthreadPoolSize = 0,
    [object[]]$SkipShader = @(),
    [switch]$SafeSkips,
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
. (Join-Path $PSScriptRoot "data_root.ps1")
Set-Pg6DataRoot $DataRoot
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
    # Full std pack (WGPK v2) streamed with HTTP Range (?streamShaders=1); the staged v1 subset is the fallback.
    if (-not $NoStreamShaders -and -not $ShaderPack -and -not $StreamShaders) {
        $found = (& python (Join-Path $PSScriptRoot "prebuilt_web.py") stream-pack --env "$StreamPack") | Select-Object -Last 1
        if ($found) { $StreamShaders = $true; $StreamPack = $found }
    }
    if (-not $ShaderPack -and -not $StreamShaders) {
        $staged = Get-ChildItem -LiteralPath (Join-Path $PrebuiltDir "build\staged-shaders") -Filter *.pack -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($staged) { $ShaderPack = $staged.FullName }
    }
}
if ($StreamShaders -and $NoStreamShaders) { throw "-StreamShaders and -NoStreamShaders are exclusive." }
if ($PthreadPoolSize -lt 0) { throw "-PthreadPoolSize must be >= 1." }
if ($effectiveLowRam -and -not $NoStreamShaders -and -not $ShaderPack -and -not $StreamShaders -and $StreamPack) {
    try {
        $found = (& python (Join-Path $PSScriptRoot "prebuilt_web.py") stream-pack --env "$StreamPack") | Select-Object -Last 1
        if ($LASTEXITCODE -eq 0 -and $found) { $StreamShaders = $true; $StreamPack = $found }
    } catch { }
}
if ($StreamShaders) {
    if (-not $StreamPack) { throw "-StreamShaders needs a v2 pack: pass -StreamPack <file> or set PLAYGTA6_NATIVE_SHADER_PACK." }
    $ShaderPack = (& python (Join-Path $PSScriptRoot "prebuilt_web.py") stream-pack --explicit "$StreamPack") | Select-Object -Last 1
    if ($LASTEXITCODE -ne 0 -or -not $ShaderPack) { throw "-StreamShaders: no usable WGPK v2 pack ($StreamPack)." }
    Write-Host "Streaming the full shader pack $ShaderPack (WGPK v2, HTTP Range, ?streamShaders=1)."
}
if (-not $Exe -or -not $GameDir) { throw "Pass -Exe and -GameDir (or set PLAYGTA6_EXE / GTA6_GAME_DIR)." }
if (-not $ShaderPack) {
    $default = Join-Path $repo "work/splash.wgsl.pack"
    if (Test-Path -LiteralPath $default) { $ShaderPack = $default }
}
if (-not $ShaderPack -or -not (Test-Path -LiteralPath $ShaderPack)) {
    $msg = "No shader pack found (without one the page stays on its loading artwork). Build one:`n" +
           "  cargo run --release -p playgta6-shaders -- pack-rdna2 <input-dir> --out work/splash.wgsl.pack`n" +
           "then pass -ShaderPack <file> or set PLAYGTA6_SHADER_PACK (work/splash.wgsl.pack is picked up automatically)."
    if ($DryRun) { Write-Warning $msg } else { throw $msg }
}
if ($ShaderPack -and (Test-Path -LiteralPath $ShaderPack -PathType Leaf) -and -not $SkipShaderRepack -and -not $AllowStale -and -not $Prebuilt) {
    $stampJsonRaw = & python (Join-Path $PSScriptRoot "artifact_stamps.py") check-shader-pack --pack $ShaderPack --repo $repo --json
    $global:LASTEXITCODE = 0
    $stampCheck = $null
    if ($stampJsonRaw) {
        try { $stampCheck = ($stampJsonRaw -join "`n") | ConvertFrom-Json } catch { $stampCheck = $null }
    }
    if ($stampCheck -and $stampCheck.stale) {
        $resolvedDump = ""
        if ($PipelineDump) {
            if (-not (Test-Path -LiteralPath $PipelineDump -PathType Container)) {
                throw "Stale shader pack detected ($($stampCheck.warning)), and -PipelineDump directory was not found: $PipelineDump"
            }
            $resolvedDump = [System.IO.Path]::GetFullPath($PipelineDump)
        } elseif ($stampCheck.autoPipelineDump -and (Test-Path -LiteralPath $stampCheck.autoPipelineDump -PathType Container)) {
            $resolvedDump = [System.IO.Path]::GetFullPath($stampCheck.autoPipelineDump)
        } else {
            throw ("Stale or unstamped shader pack detected: $($stampCheck.warning)`n" +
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
        if ($DryRun) {
            Write-Host "[dry-run] stale shader pack detected ($($stampCheck.warning))"
            Write-Host "[dry-run] auto-repacking with pipeline dump $resolvedDump -> $repackedPack"
            & (Join-Path $PSScriptRoot "build_shader_pack.ps1") -Dump $resolvedDump -OutDir $repackOutDir -MergeWith $ShaderPack -DryRun
            if ($LASTEXITCODE -ne 0) { throw "build_shader_pack.ps1 -DryRun failed (exit $LASTEXITCODE)" }
            $ShaderPack = $repackedPack
        } else {
            Write-Host "[shader-repack] stale shader pack detected ($($stampCheck.warning))"
            Write-Host "[shader-repack] auto-repacking with pipeline dump $resolvedDump (merging with $ShaderPack) -> $repackedPack"
            & (Join-Path $PSScriptRoot "build_shader_pack.ps1") -Dump $resolvedDump -OutDir $repackOutDir -MergeWith $ShaderPack
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $repackedPack -PathType Leaf)) {
                throw "Auto-repack via tools/build_shader_pack.ps1 failed (exit $LASTEXITCODE)."
            }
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
if (-not $Name) { $Name = "play-local-" + (Get-Date -Format "yyyyMMdd-HHmmss") }
$argv = @("tools/run_browser_boot.py", "--preset", "long", "--name", $Name, "--headed",
          "--exe", $Exe, "--game-dir", $GameDir, "--port", $Port, "--build-dir", $BuildDir,
          "--duration-s", $DurationS, "--report-to-log")
if ($Chrome) { $argv += @("--chrome", $Chrome) }
if ($ShaderPack) { $argv += @("--shader-pack", $ShaderPack) }
if ($InputScript -and $InputScript -ne "none") { $argv += @("--input-script", $InputScript) }
if ($StreamShaders) {
    $argv += @("--stream-shaders", "--shader-stage-dir", (Join-Path $repo "work\staged-shaders-stream"))
    if ($Prebuilt) { $argv[$argv.IndexOf("--shader-stage-dir") + 1] = (Join-Path $PrebuiltDir "build\staged-shaders-stream") }
} elseif ($NoStreamShaders) {
    $argv += "--no-stream-shaders"
}
if ($effectiveLowRam) {
    $argv += "--low-ram"
    Write-Host "[low-ram] enabled ($lowRamReason): forwarding --low-ram to run_browser_boot.py (100% lossless; opt out with -NoLowRam)"
} elseif ($NoLowRam) {
    $argv += "--no-low-ram"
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
foreach ($h in $skips) {
    $argv += @("--skip-shader", $h)
}
if ($Prebuilt) {
    $argv[$argv.IndexOf("--build-dir") + 1] = (Join-Path $PrebuiltDir "build")
    $argv += @("--boot-dir", (Join-Path $PrebuiltDir "boot"), "--out-dir", (Join-Path $PrebuiltDir "web\dist"), "--web-dir", (Join-Path $PrebuiltDir "web"))
}
if ($NoBuild) { $argv += "--no-build" }
if ($TrustBuild) { $argv += "--trust-build" }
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
