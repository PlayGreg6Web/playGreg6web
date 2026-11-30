<#
.SYNOPSIS
  Rebuild the standard shader pack from a pipeline dump with the current translator and write it to a NEW versioned
  directory (the old pack is never touched). Chains the documented tools: `playgta6-shaders pack-rdna2`,
  tools/stage_reflection_sidecar.py (--unresolved-sources) and, with -MergeWith, tools/merge_wgsl_packs.py.
.EXAMPLE
  .\tools\build_shader_pack.ps1 -Dump D:\pg6\dump -MergeWith D:\pg6\old\merged.wgsl.pack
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
  Output is derived from the game's shaders: it stays under work/ or another path outside the repository, never committed.
#>
param(
    [Parameter(Mandatory = $true)][string]$Dump,
    [string]$OutDir = "",
    [string[]]$MergeWith = @(),
    [int]$Jobs = 0,
    [switch]$Help
)
$ErrorActionPreference = "Stop"
if ($Help) { Get-Help $PSCommandPath -Detailed; exit 0 }
$repo = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath $Dump -PathType Container)) { throw "Pipeline dump directory not found: $Dump" }
foreach ($m in $MergeWith) { if (-not (Test-Path -LiteralPath $m -PathType Leaf)) { throw "-MergeWith pack not found: $m" } }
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
New-Item -ItemType Directory -Force -Path $parts | Out-Null
$pack = Join-Path $parts "std.wgsl.pack"
$summary = Join-Path $parts "pack.json"
$jobArgs = if ($Jobs -gt 0) { @("--jobs", $Jobs) } else { @() }

Push-Location $repo
try {
    Write-Host "[pack] translating $Dump -> $pack"
    # The --json summary is ~160 MB: let the process write it raw instead of piping it through PowerShell.
    $cargoArgs = @("run", "--release", "-p", "playgta6-shaders", "--", "pack-rdna2", "`"$Dump`"", "--out", "`"$pack`"", "--json") + $jobArgs
    $p = Start-Process -FilePath "cargo" -ArgumentList $cargoArgs -NoNewWindow -Wait -PassThru -RedirectStandardOutput $summary
    if ($p.ExitCode -ne 0) { throw "pack-rdna2 failed (exit $($p.ExitCode))" }
    & python tools/stage_reflection_sidecar.py $summary --out "$pack.reflect.json" --unresolved-sources --verify-pack $pack
    if ($LASTEXITCODE -ne 0) { throw "stage_reflection_sidecar failed (exit $LASTEXITCODE)" }
    $final = $pack
    if ($MergeWith.Count -gt 0) {
        $final = Join-Path $OutDir "merged.wgsl.pack"
        & python tools/merge_wgsl_packs.py $pack @MergeWith --out $final --prefer-first --verify
        if ($LASTEXITCODE -ne 0) { throw "merge_wgsl_packs failed (exit $LASTEXITCODE)" }
    }
} finally { Pop-Location }
Write-Host "[pack] done: $final"
Write-Host "[pack] use it:  `$env:PLAYGTA6_NATIVE_SHADER_PACK = '$final'; .\tools\play_native.ps1 -Prebuilt"
Write-Host "[pack] or once: .\tools\play_native.ps1 -Prebuilt -ShaderPack '$final'   (browser build: PLAYGTA6_SHADER_PACK / play_local.ps1 -ShaderPack)"
