<#
.SYNOPSIS
  Move the per-user data folder (caches, saves, prebuilt builds, recordings, screenshots, ...) to another drive.
  Default source: %LOCALAPPDATA%\playgta6. Afterwards set PLAYGTA6_DATA_ROOT to the new folder so every tool and the
  runtime look there (same subfolder names; see docs/PLAY_LOCALLY.md, "Moving the data to another drive").
.EXAMPLE
  .\tools\move_data_root.ps1 -To D:\pg6-data -DryRun     # list what would move, check free space, change nothing
  .\tools\move_data_root.ps1 -To D:\pg6-data             # robocopy /MOVE, then prints the variable to set
.NOTES
  Refuses while playgta6_boot, pg6_native_exec or play_native (-BusyProcessNames, names without .exe) are running (a dry run only warns). The target must be
  empty or missing (-Resume continues an interrupted move into a non-empty target). The nb-<hash> build directories
  stay where they are by default (CMake build trees keep absolute paths; they are regenerated from the caches, delete
  them or pass -IncludeBuildDirs). Nothing is deleted outside what robocopy moves, and this script never sets
  environment variables: it prints the commands.
#>
param(
    [Parameter(Mandatory = $true)][string]$To,
    [string]$From = "",
    [switch]$DryRun,
    [switch]$Resume,
    [switch]$IncludeBuildDirs,
    [string[]]$BusyProcessNames = @("playgta6_boot", "pg6_native_exec", "play_native"),
    [switch]$Help
)
$ErrorActionPreference = "Stop"

function Get-FullPath([string]$Path) {
    return [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
}

function Test-IsUnder([string]$Child, [string]$Parent) {
    $c = (Get-FullPath $Child) + "\"
    $p = (Get-FullPath $Parent) + "\"
    return $c.StartsWith($p, [System.StringComparison]::OrdinalIgnoreCase)
}

function Get-BusyProcesses {
    return @(Get-Process -Name $BusyProcessNames -ErrorAction SilentlyContinue)
}

function Get-FolderBytes([string]$Path) {
    $sum = (Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $sum) { return 0 }
    return [int64]$sum
}

function Format-Gb([int64]$Bytes) { return ("{0:N1} GB" -f ($Bytes / 1GB)) }

if ($Help) { Get-Help $PSCommandPath -Full; exit 0 }

if (-not $From) { $From = Join-Path $env:LOCALAPPDATA "playgta6" }
$src = Get-FullPath $From
$dst = Get-FullPath $To

if (-not (Test-Path -LiteralPath $src -PathType Container)) { throw "Nothing to move: $src does not exist." }
if ($src -ieq $dst) { throw "Source and target are the same folder: $src" }
if (Test-IsUnder $dst $src) { throw "The target $dst is inside the source $src." }
if (Test-IsUnder $src $dst) { throw "The source $src is inside the target $dst." }

$busy = Get-BusyProcesses
if ($busy.Count -gt 0) {
    $names = ($busy | ForEach-Object { "$($_.ProcessName) (pid $($_.Id))" }) -join ", "
    $msg = "Running now: $names. Close it first; it holds files under $src."
    if ($DryRun) { Write-Warning $msg } else { throw $msg }
}

if ((Test-Path -LiteralPath $dst) -and -not $Resume) {
    $existing = Get-ChildItem -LiteralPath $dst -Force -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($existing) { throw "Target $dst is not empty. Pick an empty folder, or pass -Resume to continue an interrupted move." }
}

$excludeDirs = @()
if (-not $IncludeBuildDirs) { $excludeDirs = @("/XD", "nb-*") }
$left = @()
if (-not $IncludeBuildDirs) { $left = @(Get-ChildItem -LiteralPath $src -Directory -Filter "nb-*" -Force -ErrorAction SilentlyContinue) }

$srcRoot = [System.IO.Path]::GetPathRoot($src)
$dstRoot = [System.IO.Path]::GetPathRoot($dst)
$sizeBytes = Get-FolderBytes $src
foreach ($d in $left) { $sizeBytes -= (Get-FolderBytes $d.FullName) }
Write-Host "[move-data] source $src ($(Format-Gb $sizeBytes) to move)"
Write-Host "[move-data] target $dst"
if ($srcRoot -ine $dstRoot) {
    $drive = Get-PSDrive -Name $dstRoot.Substring(0, 1) -ErrorAction SilentlyContinue
    if ($drive -and $drive.Free -lt $sizeBytes) {
        throw "Not enough space on ${dstRoot}: $(Format-Gb $drive.Free) free, $(Format-Gb $sizeBytes) needed."
    }
}
if ($left.Count -gt 0) {
    Write-Host "[move-data] left in place (regenerable build dirs, -IncludeBuildDirs moves them): $(($left | ForEach-Object { $_.Name }) -join ', ')"
}

$roboArgs = @($src, $dst, "/E", "/MOVE", "/COPY:DAT", "/DCOPY:DAT", "/XJ", "/R:2", "/W:2", "/NP") + $excludeDirs
if ($DryRun) {
    $roboArgs += @("/L", "/NFL", "/NDL")
    Write-Host "[move-data] dry run: robocopy $($roboArgs -join ' ')"
} else {
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
}
& robocopy @roboArgs
$code = $LASTEXITCODE
if ($code -ge 8) { throw "robocopy failed (exit code $code); nothing was deleted that it did not copy. Re-run with -Resume after fixing the cause." }

if ($DryRun) {
    Write-Host "[move-data] dry run only: nothing was moved. Re-run without -DryRun to move."
    exit 0
}

# robocopy /MOVE leaves the (empty) source root behind; remove it only when it really is empty.
if ((Test-Path -LiteralPath $src) -and -not (Get-ChildItem -LiteralPath $src -Force -ErrorAction SilentlyContinue)) {
    Remove-Item -LiteralPath $src -Force
}
Write-Host "[move-data] moved to $dst. Now make every tool and the runtime use it (new PowerShell windows pick it up):"
Write-Host "    setx PLAYGTA6_DATA_ROOT `"$dst`""
Write-Host "    `$env:PLAYGTA6_DATA_ROOT = `"$dst`"   # this window only"
Write-Host "[move-data] individual overrides (PLAYGTA6_OBJ_CACHE, PLAYGTA6_PREBUILT_DIR, PLAYGTA6_SAVE_DIR, ...) still win; unset any that point at the old folder."
exit 0
