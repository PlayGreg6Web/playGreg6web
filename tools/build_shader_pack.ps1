<#
.SYNOPSIS
  Rebuild the standard shader pack from a pipeline dump with the current translator and write it to a NEW versioned
  directory (the old pack is never touched). Chains the documented tools: `playgta6-shaders pack-rdna2`,
  tools/stage_reflection_sidecar.py (--unresolved-sources) and, with -MergeWith, tools/merge_wgsl_packs.py.
.EXAMPLE
  .\tools\build_shader_pack.ps1 -Dump D:\pg6\dump -MergeWith D:\pg6\old\merged.wgsl.pack
  .\tools\build_shader_pack.ps1 -Dump D:\pg6\dump -MergeWith D:\pg6\old\merged.wgsl.pack -FromReport D:\pg6\boot-report.json
  $env:PLAYGTA6_NATIVE_SHADER_PACK = "<printed merged.wgsl.pack>"; .\tools\play_native.ps1 -Prebuilt
.NOTES
  -Dump        directory of stage blobs written by a native boot (`python tools/run_native_boot.py --preset long
               --dump-pipelines <dir> ...`, the harness's --dump-pipelines), or any input dir pack-rdna2 accepts. Use a fresh
               dump: the translator only packs what the dump holds.
  -OutDir      default work/shader-packs/<short commit>[-N] (gitignored; never reuses an existing directory).
  -MergeWith   older packs (with their .reflect.json) to union in; the new pack wins every stage it has a sidecar entry
               for (merge_wgsl_packs.py --prefer-first: an old entry with more resolved bindings must not mask a
               translator fix), so stages missing from the dump are kept. The merged pack is <OutDir>\merged.wgsl.pack (+ .reflect.json), the plain new pack is in
               <OutDir>\parts\. Pass the merged file to play_native.ps1 -ShaderPack / PLAYGTA6_NATIVE_SHADER_PACK.
  -Manifest    the dump's manifest.json, passed to pack-rdna2 as `--manifest`. Default: <Dump>\manifest.json when it exists.
               Without it the translator sees only loose blobs and cannot type fragment MRT outputs from the pipelines'
               rtv_formats (uint/sint render targets then come out as Float and the pipeline fails to create), nor
               pair stages; a dump without a manifest warns.
  -OnlyHashesFile  optional path to a hex-hash allowlist file (`0x<16-hex>` per line, `#` comments allowed) passed to
               `pack-rdna2 --only-hashes-file` to translate only that active subset (plus paired manifest VS/PS stages).
               Combine with `-MergeWith` for ~45-90s delta repacks.
  -FromReport  one or more browser diagnostic reports (`playgta6-diagnostic-report*.json`), native `boot-report.json`,
               `boot.log` files, or run directories; extracts active shader hashes via `tools/extract_active_shader_hashes.py`
               and passes them to `pack-rdna2 --only-hashes-file`.
  -SampleTypeHints  a run's `sample_type_hints.json` (native executor or browser HUD: integer views bound as a dummy on a
               `texture_*<f32>` slot), passed to `pack-rdna2 --sample-type-hints`: those slots become
               `texture_*<u32|i32>` (#663). Several runs: merge them first (tools/merge_sample_type_hints.py).
               When omitted, automatically uses `work/sample_type_hints.json` if present (pass `-NoSampleTypeHints` to skip).
  -NoSampleTypeHints  skip auto-discovering `work/sample_type_hints.json` when `-SampleTypeHints` is not set.
  -StorageFormatHints  one or more `storage_format_hints.json` files or native run directories (runtime-recorded storage
               texture UAV formats), passed to `pack-rdna2 --storage-format-hints`: those slots receive their exact
               WebGPU `StorageFormat` instead of defaulting to `rgba8unorm`. When multiple files or any directory are
               provided, `tools/merge_storage_format_hints.py` merges them into `<OutDir>\parts\storage_format_hints.merged.json`
               (latest-wins per `(hash, group, binding)`, lossless core format normalization). You can also run
               `python tools/merge_storage_format_hints.py work/storage_format_hints.json work/native-boot/runs/... -o work/storage_format_hints.json`
               standalone to refresh the shared hints file (kept gitignored under `work/`). When omitted, automatically
               uses `work/storage_format_hints.json` if present (pass `-NoStorageFormatHints` to skip).
  -NoStorageFormatHints  skip auto-discovering `work/storage_format_hints.json` when `-StorageFormatHints` is not set.
  -StrictHints  `pack-rdna2 --strict-hints`: fail the build when any stage with matching sample-type or storage-format
               hints fails hinted Pass-2 translation/validation instead of falling back to the unhinted stage.
  -ShaderCache  per-shader translation cache directory, passed to `pack-rdna2 --shader-cache` (ROADMAP B1). Default:
               $env:PLAYGTA6_SHADER_CACHE, else work/shader_cache. A stage whose code, translate options and hints match a
               cached result from the same translator sources is not translated again, so an unchanged full rebuild skips
               nearly all translation. Any change under shaders/ (or Cargo.lock) starts a fresh cache and deletes the old
               one. Holds WGSL derived from the game: keep it under work/ or outside the repository.
  -NoShaderCache  translate every stage (no cache read or write).
  -Jobs        worker threads for `pack-rdna2 --jobs`. Default `0` uses all logical CPU cores (`[Environment]::ProcessorCount`).
  -Verify      after building, run the offline WGSL gate on the final pack (tools/check_shader_pack.py: naga parses and
               validates every module; counts by error class + sample hashes, no source) and write the report to
               <OutDir>\wgsl-check.json. Failing modules do not delete the pack; the script exits 1 so it is not mistaken for
               a clean one. Adds a release build of the check_wgsl_pack example and a few minutes on a multi-GiB pack.
  -Tint        with -Verify: path to Dawn's tint.exe (from a Dawn build tree). Every module is also validated with Tint, the
               compiler the native runtime uses; naga-vs-Tint disagreements are reported as their own classes and the per-module
               table goes to <OutDir>\wgsl-check.tsv. Optional: without it only naga runs.
  -Target      Browser (default) or Native: `pack-rdna2 --target`. Browser drops the runtime-array index clamps Tint's
               robustness transform repeats (zero-OOB guards stay; #2419). Native keeps them (a pack for Dawn native only).
  -PrewarmList  one or more browser pipeline warm lists saved by earlier runs (.pg6w; `?pipelineWarmExport=1` with
               --dump-pipelines, `run_browser_boot.py --save-warm-list`, web/workers/pipeline_warm_list.js). Written next to the
               final pack as <pack>.prewarm.pg6w by `tools/pack_prewarm_list.py --merge-existing`: the lists are united (one run
               seldom reaches every pipeline), capped like the worker's prewarm and checked against the final pack (under 50%
               matching pipelines fails the build). A first browser launch then compiles those pipelines during the intro (#2419).
  -PrewarmFromProfile  one or more Chrome user-data-dirs whose saved warm list (OPFS) is extracted with
               tools/collect_warm_list.py into <OutDir>\parts\ and used like -PrewarmList. Read-only on the profile; combinable
               with -PrewarmList.
  -NoIrOpt     `pack-rdna2 --no-ir-opt`: translate with every IR optimisation pass off, to bisect a shader regression
               (ROADMAP S4). The per-shader cache keys on these settings, so cached outputs of the other modes are not reused.
  -IrOptDisable  comma-separated pass names for `pack-rdna2 --ir-opt-disable` (e.g. `oneshot_loop_opt,ro_hoist`); an
               unknown name fails and lists the valid ones.
  -NoWgslMinify  `pack-rdna2 --no-wgsl-minify`: keep browser-pack WGSL unminified.
  -StrictWgsl  `pack-rdna2 --strict-wgsl`: fail the build when any stage failed the WGSL parse/validation check. Without it
               those stages are left out of the pack and listed on stderr ([wgsl-check] lines; full list in parts\pack.json).
  -DryRun      print the commands that would run (and the resolved manifest) without building or writing anything.
  build-info.json  written next to the output (<OutDir>\build-info.json): the lineage of this pack (translator commit and
               dirty flag, dump, manifest, merge inputs with size and mtime, flags, output paths). status is "started" until
               the build finishes and "done" afterwards, so a failed build still says what it was. Paths only, no game bytes.
  Lineage, verification and the table of packs built so far: docs/SHADER_PACKS.md.
  Output is derived from the game's shaders: it stays under work/ or another path outside the repository, never committed.
#>
param(
    [Parameter(Mandatory = $true)][string]$Dump,
    [string]$OutDir = "",
    [string[]]$MergeWith = @(),
    [string]$Manifest = "",
    [string]$OnlyHashesFile = "",
    [string[]]$FromReport = @(),
    [string]$SampleTypeHints = "",
    [switch]$NoSampleTypeHints,
    [string[]]$StorageFormatHints = @(),
    [switch]$NoStorageFormatHints,
    [switch]$StrictHints,
    [string]$ShaderCache = "",
    [switch]$NoShaderCache,
    [int]$Jobs = 0,
    [switch]$Verify,
    [string]$Tint = "",
    [ValidateSet("Browser", "Native")][string]$Target = "Browser",
    [string[]]$PrewarmList = @(),
    [string[]]$PrewarmFromProfile = @(),
    [switch]$NoIrOpt,
    [string]$IrOptDisable = "",
    [switch]$NoWgslMinify,
    [switch]$StrictWgsl,
    [switch]$DryRun,
    [switch]$Help
)
# Windows PowerShell 5.1 turns every native stderr line (python/node progress such as wgsl_pack_meta.cjs "2000/N") into a
# terminating error under "Stop" when the caller redirects (2>&1, *>, a background job), failing a finished build. So: no stop on
# stderr; cmdlets that must fail loudly carry -ErrorAction Stop and each native step checks $LASTEXITCODE and throws.
$ErrorActionPreference = "Continue"
if ($Help) { Get-Help $PSCommandPath -Detailed; exit 0 }
$repo = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath $Dump -PathType Container)) { throw "Pipeline dump directory not found: $Dump" }
if (-not $Manifest) {
    $auto = Join-Path $Dump "manifest.json"
    if (Test-Path -LiteralPath $auto -PathType Leaf) { $Manifest = $auto }
    else { Write-Warning "no manifest.json in ${Dump}: render-target formats (rtv_formats) are unknown to the translator, uint/sint fragment outputs will be typed Float" }
} elseif (-not (Test-Path -LiteralPath $Manifest -PathType Leaf)) { throw "-Manifest not found: $Manifest" }
foreach ($m in $MergeWith) { if (-not (Test-Path -LiteralPath $m -PathType Leaf)) { throw "-MergeWith pack not found: $m" } }
if ($OnlyHashesFile -and -not (Test-Path -LiteralPath $OnlyHashesFile -PathType Leaf)) { throw "-OnlyHashesFile not found: $OnlyHashesFile" }
if ($SampleTypeHints) {
    if (-not (Test-Path -LiteralPath $SampleTypeHints -PathType Leaf)) { throw "-SampleTypeHints not found: $SampleTypeHints" }
} elseif (-not $NoSampleTypeHints) {
    $autoHints = Join-Path $repo "work/sample_type_hints.json"
    if (Test-Path -LiteralPath $autoHints -PathType Leaf) {
        $SampleTypeHints = $autoHints
        Write-Host "[pack] auto-using work/sample_type_hints.json"
    }
}
$resolvedStorageFormatHintInputs = @()
if ($StorageFormatHints.Count -gt 0) {
    foreach ($sh in $StorageFormatHints) {
        if (-not (Test-Path -LiteralPath $sh)) { throw "-StorageFormatHints input not found: $sh" }
        $resolvedStorageFormatHintInputs += [IO.Path]::GetFullPath($sh)
    }
} elseif (-not $NoStorageFormatHints) {
    $autoStorageHints = Join-Path $repo "work/storage_format_hints.json"
    if (Test-Path -LiteralPath $autoStorageHints -PathType Leaf) {
        $resolvedStorageFormatHintInputs = @([IO.Path]::GetFullPath($autoStorageHints))
        Write-Host "[pack] auto-using work/storage_format_hints.json"
    }
}
$needsStorageHintsMerge = ($resolvedStorageFormatHintInputs.Count -gt 1) -or (
    ($resolvedStorageFormatHintInputs.Count -eq 1) -and (Test-Path -LiteralPath $resolvedStorageFormatHintInputs[0] -PathType Container)
)
$resolvedPrewarmLists = @()
foreach ($l in $PrewarmList) {
    if (-not (Test-Path -LiteralPath $l -PathType Leaf)) { throw "-PrewarmList not found: $l" }
    $resolvedPrewarmLists += (Resolve-Path -LiteralPath $l -ErrorAction Stop).ProviderPath
}
$resolvedPrewarmProfiles = @()
foreach ($d in $PrewarmFromProfile) {
    if (-not (Test-Path -LiteralPath $d -PathType Container)) { throw "-PrewarmFromProfile directory not found: $d" }
    $resolvedPrewarmProfiles += (Resolve-Path -LiteralPath $d -ErrorAction Stop).ProviderPath
}
foreach ($r in $FromReport) { if (-not (Test-Path -LiteralPath $r)) { throw "-FromReport input not found: $r" } }
if (-not $OutDir) {
    $short = (& git -C $repo rev-parse --short=8 HEAD).Trim()
    $OutDir = Join-Path $repo "work/shader-packs/$short"
    $n = 1
    while (Test-Path -LiteralPath $OutDir) { $n++; $OutDir = Join-Path $repo "work/shader-packs/$short-$n" }
} elseif (Test-Path -LiteralPath $OutDir) {
    throw "Output directory exists: $OutDir (pick a new one; packs are versioned, never overwritten)."
}
$OutDir = [IO.Path]::GetFullPath($OutDir)
$parts = Join-Path $OutDir "parts"
if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $parts -ErrorAction Stop | Out-Null }
$pack = Join-Path $parts "std.wgsl.pack"
$summary = Join-Path $parts "pack.json"
$preferFirst = $MergeWith.Count -gt 0
$effectiveJobs = if ($Jobs -gt 0) { $Jobs } else { [Math]::Max(1, [Environment]::ProcessorCount) }
$jobArgs = @("--jobs", $effectiveJobs)
if ($NoShaderCache) { $ShaderCache = "" }
elseif (-not $ShaderCache) { $ShaderCache = if ($env:PLAYGTA6_SHADER_CACHE) { $env:PLAYGTA6_SHADER_CACHE } else { Join-Path $repo "work/shader_cache" } }
$shaderCacheArgs = if ($ShaderCache) { @("--shader-cache", "`"$([IO.Path]::GetFullPath($ShaderCache))`"") } else { @() }
$extractInputs = @()
$resolvedOnlyHashesFile = ""
if ($FromReport.Count -gt 0) {
    if ($OnlyHashesFile) { $extractInputs += [IO.Path]::GetFullPath($OnlyHashesFile) }
    foreach ($r in $FromReport) { $extractInputs += [IO.Path]::GetFullPath($r) }
    $resolvedOnlyHashesFile = Join-Path $parts "active-hashes.txt"
} elseif ($OnlyHashesFile) {
    $resolvedOnlyHashesFile = [IO.Path]::GetFullPath($OnlyHashesFile)
}
$onlyHashesArgs = if ($resolvedOnlyHashesFile) { @("--only-hashes-file", "`"$resolvedOnlyHashesFile`"") } else { @() }
$sampleTypeArgs = if ($SampleTypeHints) { @("--sample-type-hints", "`"$([IO.Path]::GetFullPath($SampleTypeHints))`"") } else { @() }
$resolvedStorageFormatHintsFile = ""
if ($needsStorageHintsMerge) {
    $resolvedStorageFormatHintsFile = Join-Path $parts "storage_format_hints.merged.json"
} elseif ($resolvedStorageFormatHintInputs.Count -eq 1) {
    $resolvedStorageFormatHintsFile = $resolvedStorageFormatHintInputs[0]
}
$storageFormatArgs = if ($resolvedStorageFormatHintsFile) { @("--storage-format-hints", "`"$resolvedStorageFormatHintsFile`"") } else { @() }
# Manifest mode is strict about vertex shaders missing outputs a paired fragment shader reads and then fails the whole
# pack on one such pair; --best-effort records those stages as failures and packs the rest.
$bisectArgs = @()
if ($NoIrOpt) { $bisectArgs += "--no-ir-opt" }
if ($IrOptDisable) { $bisectArgs += @("--ir-opt-disable", $IrOptDisable) }
if ($NoWgslMinify) { $bisectArgs += "--no-wgsl-minify" }
if ($StrictWgsl) { $bisectArgs += "--strict-wgsl" }
if ($StrictHints) { $bisectArgs += "--strict-hints" }
$manifestArgs = if ($Manifest) { @("--manifest", "`"$Manifest`"", "--best-effort") } else { @() }

function Get-BuildInfo([string]$Status, [string]$Final) {
    $dirty = [bool](& git -C $repo status --porcelain --untracked-files=no)
    [ordered]@{
        schema = "playgta6-shader-pack-build-info"
        version = 1
        status = $Status
        built_at_utc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
        commit = (& git -C $repo rev-parse HEAD).Trim()
        dirty = $dirty
        dump = [IO.Path]::GetFullPath($Dump)
        manifest = $(if ($Manifest) { [IO.Path]::GetFullPath($Manifest) } else { $null })
        only_hashes_file = $(if ($resolvedOnlyHashesFile) { $resolvedOnlyHashesFile } else { $null })
        from_report = @($FromReport | ForEach-Object { [IO.Path]::GetFullPath($_) })
        storage_format_hints = @($resolvedStorageFormatHintInputs)
        merge_with = @($MergeWith | ForEach-Object { $f = Get-Item -LiteralPath $_ -ErrorAction Stop; [ordered]@{ path = $f.FullName; bytes = $f.Length; modified_utc = $f.LastWriteTimeUtc.ToString("yyyy-MM-ddTHH:mm:ssZ") } })
        flags = [ordered]@{ best_effort = [bool]$Manifest; manifest = [bool]$Manifest; jobs = $effectiveJobs; delta_pack = [bool]$resolvedOnlyHashesFile; unresolved_sources = $true; unresolved_reasons = $true; prefer_first = $preferFirst; verify = [bool]$Verify; target = $Target.ToLowerInvariant(); shader_cache = [bool]$ShaderCache; prewarm_list = [bool]($resolvedPrewarmLists.Count + $resolvedPrewarmProfiles.Count); no_ir_opt = [bool]$NoIrOpt; ir_opt_disable = $(if ($IrOptDisable) { $IrOptDisable } else { $null }); no_wgsl_minify = [bool]$NoWgslMinify; strict_wgsl = [bool]$StrictWgsl; strict_hints = [bool]$StrictHints }
        pack = $pack
        merged = $(if ($MergeWith.Count -gt 0) { Join-Path $OutDir "merged.wgsl.pack" } else { $null })
        wgsl_check = $(if ($Verify) { $wgslCheck } else { $null })
        final = $(if ($Final) { $Final } else { $null })
    } | ConvertTo-Json -Depth 5
}
$buildInfo = Join-Path $OutDir "build-info.json"
$wgslCheck = Join-Path $OutDir "wgsl-check.json"
$wgslDetail = Join-Path $OutDir "wgsl-check.tsv"

Push-Location $repo
try {
    $deltaSuffix = if ($resolvedOnlyHashesFile) { ", delta=$resolvedOnlyHashesFile" } else { "" }
    Write-Host "[pack] translating $Dump -> $pack (jobs=$effectiveJobs$deltaSuffix)"
    # The --json summary is ~160 MB: let the process write it raw instead of piping it through PowerShell.
    $cargoArgs = @("run", "--release", "-p", "playgta6-shaders", "--", "pack-rdna2", "`"$Dump`"") + $manifestArgs + @("--out", "`"$pack`"", "--json") + $onlyHashesArgs + $sampleTypeArgs + $storageFormatArgs + $shaderCacheArgs + $jobArgs + @("--target", $Target.ToLowerInvariant()) + $bisectArgs
    if ($DryRun) {
        Write-Host "[dry-run] build-info.json -> $buildInfo"
        Write-Host (Get-BuildInfo "dry-run" "")
        if ($FromReport.Count -gt 0) {
            $extractArgsText = ($extractInputs | ForEach-Object { '"' + $_ + '"' }) -join ' '
            Write-Host "[dry-run] python tools/extract_active_shader_hashes.py $extractArgsText --out `"$resolvedOnlyHashesFile`""
        }
        if ($needsStorageHintsMerge) {
            $mergeHintArgsText = ($resolvedStorageFormatHintInputs | ForEach-Object { '"' + $_ + '"' }) -join ' '
            Write-Host "[dry-run] python tools/merge_storage_format_hints.py $mergeHintArgsText --out `"$resolvedStorageFormatHintsFile`""
        }
        Write-Host "[dry-run] cargo $($cargoArgs -join ' ') > $summary"
        Write-Host "[dry-run] python tools/stage_reflection_sidecar.py $summary --out $pack.reflect.json --unresolved-sources --verify-pack $pack"
        $stampFlag = if ($Manifest) { " --manifest-used" } else { "" }
        Write-Host "[dry-run] python tools/artifact_stamps.py write-shader-stamp --pack $pack --repo $repo --emit-interstage$stampFlag"
        if ($MergeWith.Count -gt 0) {
            $dryMerged = Join-Path $OutDir "merged.wgsl.pack"
            Write-Host "[dry-run] python tools/merge_wgsl_packs.py $pack $($MergeWith -join ' ') --out $dryMerged --prefer-first --verify"
            Write-Host "[dry-run] python tools/artifact_stamps.py write-shader-stamp --pack $dryMerged --repo $repo --emit-interstage$stampFlag"
        }
        $dryLists = @($resolvedPrewarmLists)
        for ($i = 0; $i -lt $resolvedPrewarmProfiles.Count; $i++) {
            $dryLists += Join-Path $parts "warm-from-profile-$i.pg6w"
            Write-Host "[dry-run] python tools/collect_warm_list.py --profile $($resolvedPrewarmProfiles[$i]) --out $($dryLists[-1])"
        }
        if ($dryLists.Count -gt 0) { Write-Host "[dry-run] python tools/pack_prewarm_list.py $($dryLists -join ' ') --pack <final pack> --merge-existing" }
        Write-Host "[dry-run] node tools/wgsl_pack_meta.cjs write --pack <final pack>"
        if ($Verify) { Write-Host "[dry-run] python tools/check_shader_pack.py <final pack> --json-out $wgslCheck$(if ($Tint) { " --tint $Tint --detail-out $wgslDetail" })" }
        exit 0
    }
    [IO.File]::WriteAllText($buildInfo, (Get-BuildInfo "started" ""))
    # Extract the profiles' lists first: a profile without a saved list fails before the long translation.
    $prewarmInputs = @($resolvedPrewarmLists)
    for ($i = 0; $i -lt $resolvedPrewarmProfiles.Count; $i++) {
        $extracted = Join-Path $parts "warm-from-profile-$i.pg6w"
        & python tools/collect_warm_list.py --profile $resolvedPrewarmProfiles[$i] --out $extracted
        if ($LASTEXITCODE -ne 0) { throw "collect_warm_list failed (exit $LASTEXITCODE) for $($resolvedPrewarmProfiles[$i])" }
        $prewarmInputs += $extracted
    }
    if ($FromReport.Count -gt 0) {
        & python tools/extract_active_shader_hashes.py @extractInputs --out $resolvedOnlyHashesFile
        if ($LASTEXITCODE -ne 0) { throw "extract_active_shader_hashes failed (exit $LASTEXITCODE)" }
    }
    if ($needsStorageHintsMerge) {
        & python tools/merge_storage_format_hints.py @resolvedStorageFormatHintInputs --out $resolvedStorageFormatHintsFile
        if ($LASTEXITCODE -ne 0) { throw "merge_storage_format_hints failed (exit $LASTEXITCODE)" }
    }
    # Below-normal priority and no start while a perf boot holds the boot lock (tools/build_yield.py).
    # stderr (cargo, the [wgsl-check] report, errors) goes to parts\pack-stderr.log: a child of Start-Process writes past a
    # caller's *> redirect, so the report lines are echoed from the file.
    $packStderr = Join-Path $parts "pack-stderr.log"
    $p = Start-Process -FilePath "python" -ArgumentList (@("`"$(Join-Path $PSScriptRoot "build_yield.py")`"", "run", "--", "cargo") + $cargoArgs) -NoNewWindow -Wait -PassThru -RedirectStandardOutput $summary -RedirectStandardError $packStderr
    $packLines = @(Get-Content -LiteralPath $packStderr -ErrorAction SilentlyContinue)
    $packLines | Where-Object { $_ -match '^(\[wgsl-check\]|\[shader-cache\]|\[hints\]|error)' } | ForEach-Object { Write-Host $_ }
    if ($p.ExitCode -ne 0) { $packLines | Select-Object -Last 20 | ForEach-Object { Write-Host $_ }; throw "pack-rdna2 failed (exit $($p.ExitCode)); stderr: $packStderr" }
    & python tools/stage_reflection_sidecar.py $summary --out "$pack.reflect.json" --unresolved-sources --verify-pack $pack
    if ($LASTEXITCODE -ne 0) { throw "stage_reflection_sidecar failed (exit $LASTEXITCODE)" }
    $stampArgs = @("tools/artifact_stamps.py", "write-shader-stamp", "--pack", $pack, "--repo", $repo, "--emit-interstage")
    if ($Manifest) { $stampArgs += "--manifest-used" }
    & python @stampArgs
    if ($LASTEXITCODE -ne 0) { throw "artifact_stamps write-shader-stamp failed (exit $LASTEXITCODE)" }
    $final = $pack
    if ($MergeWith.Count -gt 0) {
        $final = Join-Path $OutDir "merged.wgsl.pack"
        & python tools/merge_wgsl_packs.py $pack @MergeWith --out $final --prefer-first --verify
        if ($LASTEXITCODE -ne 0) { throw "merge_wgsl_packs failed (exit $LASTEXITCODE)" }
        $mergedStampArgs = @("tools/artifact_stamps.py", "write-shader-stamp", "--pack", $final, "--repo", $repo, "--emit-interstage")
        if ($Manifest) { $mergedStampArgs += "--manifest-used" }
        & python @mergedStampArgs
        if ($LASTEXITCODE -ne 0) { throw "artifact_stamps write-shader-stamp failed (exit $LASTEXITCODE)" }
    }
    if ($prewarmInputs.Count -gt 0) {
        & python tools/pack_prewarm_list.py @prewarmInputs --pack $final --merge-existing
        if ($LASTEXITCODE -ne 0) { throw "pack_prewarm_list failed (exit $LASTEXITCODE)" }
    }
    # #2419: the worker's per-shader WGSL metadata (<pack>.wgslmeta.json), so it skips the JS parse in game.
    if (Get-Command node -ErrorAction SilentlyContinue) {
        & node --no-warnings tools/wgsl_pack_meta.cjs write --pack $final
        if ($LASTEXITCODE -ne 0) { throw "wgsl_pack_meta write failed (exit $LASTEXITCODE)" }
    } else {
        Write-Warning "node not found: no $final.wgslmeta.json (the worker parses WGSL in JS instead)"
    }
    [IO.File]::WriteAllText($buildInfo, (Get-BuildInfo "done" $final))
    if ($Verify) {
        Write-Host "[pack] verify: naga parse + validate of every module in $final"
        $checkArgs = @($final, "--json-out", $wgslCheck)
        if ($Tint) { $checkArgs += @("--tint", $Tint, "--detail-out", $wgslDetail) }
        & python tools/check_shader_pack.py @checkArgs
        $verifyExit = $LASTEXITCODE
    }
} finally { Pop-Location }
Write-Host "[pack] done: $final"
Write-Host "[pack] use it:  `$env:PLAYGTA6_NATIVE_SHADER_PACK = '$final'; .\tools\play_native.ps1 -Prebuilt"
Write-Host "[pack] or once: .\tools\play_native.ps1 -Prebuilt -ShaderPack '$final'   (browser build: PLAYGTA6_SHADER_PACK / play_local.ps1 -ShaderPack)"
if ($Verify -and $verifyExit -ne 0) {
    Write-Warning "wgsl check failed (exit $verifyExit): see $wgslCheck; do not switch to this pack before a boot compares it with the play pack (docs/SHADER_PACKS.md)"
    exit 1
}
