# Dot-sourced by play_native.ps1, play_local.ps1, update_prebuilt.ps1: PLAYGTA6_DATA_ROOT (or -DataRoot) keeps
# every per-user data folder under one root with the same subfolder names as %LOCALAPPDATA%\playgta6.
# Unset, the defaults are unchanged. See tools/data_root.py and docs/PLAY_LOCALLY.md.

# -DataRoot wins over the environment; the full path is exported so python and the harness started below agree.
function Set-Pg6DataRoot {
    param([string]$DataRoot = "")
    if ($DataRoot -and $DataRoot.Trim()) {
        $env:PLAYGTA6_DATA_ROOT = [System.IO.Path]::GetFullPath($DataRoot.Trim())
    }
}

# "<root>\<name>" when a data root is set, else "%LOCALAPPDATA%\playgta6\<name>" ($null when neither exists).
function Get-Pg6DataDir {
    param([Parameter(Mandatory = $true)][string]$Name, [string]$DataRoot = $env:PLAYGTA6_DATA_ROOT)
    if ($DataRoot -and $DataRoot.Trim()) { return Join-Path $DataRoot.Trim() $Name }
    if (-not $env:LOCALAPPDATA) { return $null }
    return Join-Path $env:LOCALAPPDATA "playgta6\$Name"
}
