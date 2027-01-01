[CmdletBinding()]
param(
    [string]$PortableRoot = (Join-Path $env:USERPROFILE 'Downloads\ComfyUI-Setup\ComfyUI_windows_portable'),
    [string[]]$ExtraModelPathsConfig = @(),
    [string[]]$ComfyArguments = @(),
    [switch]$InspectRunning
)

$ErrorActionPreference = 'Stop'
if ($InspectRunning) {
    $processes = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match 'ComfyUI' -and $_.CommandLine -match 'main\.py' })
    if ($processes.Count -eq 0) {
        Write-Host "No matching ComfyUI Python process found."
    }
    foreach ($process in $processes) {
        [pscustomobject]@{
            ProcessId = $process.ProcessId
            FastDiskFlag = [bool]($process.CommandLine -match '(?:^|\s)--fast-disk(?:\s|$)')
            DisableFastDiskFlag = [bool]($process.CommandLine -match '(?:^|\s)--disable-fast-disk(?:\s|$)')
            CommandLine = $process.CommandLine
        } | Format-List
    }
    return
}
# Prefer the SSD copies whenever duplicate model names exist.
$ssdConfig = Join-Path (Split-Path $PSScriptRoot -Parent) 'config\gtrg-ssd-priority.yaml'
if (!(Test-Path -LiteralPath $ssdConfig -PathType Leaf)) { throw "SSD priority config missing: $ssdConfig" }
$ExtraModelPathsConfig = @($ExtraModelPathsConfig) + @($ssdConfig)
$python = Join-Path $PortableRoot 'python_embeded\python.exe'
$main = Join-Path $PortableRoot 'ComfyUI\main.py'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python not found: $python" }
if (!(Test-Path -LiteralPath $main -PathType Leaf)) { throw "ComfyUI not found: $main" }
if ($ComfyArguments -contains '--disable-fast-disk') {
    throw '--disable-fast-disk overrides --fast-disk. Remove it to enable fast disk.'
}
foreach ($config in $ExtraModelPathsConfig) {
    if (!(Test-Path -LiteralPath $config -PathType Leaf)) { throw "Model paths config not found: $config" }
}
$arguments = @('-s', $main, '--windows-standalone-build', '--fast-disk')
if ($ExtraModelPathsConfig.Count -gt 0) {
    $arguments += '--extra-model-paths-config'
    $arguments += $ExtraModelPathsConfig
}
$arguments += $ComfyArguments
$conflicting = @($ComfyArguments | Where-Object { $_ -in @('--disable-dynamic-vram', '--cpu', '--gpu-only', '--highvram') })
if ($conflicting.Count -gt 0) {
    Write-Warning ("These flags can disable dynamic VRAM: " + ($conflicting -join ', '))
}
Write-Host "Starting ComfyUI with --fast-disk"
Write-Host "Model path configuration: $($ExtraModelPathsConfig -join ', ')"
Write-Host "Python: $python"
Write-Host "ComfyUI: $main"
Write-Host "Check the model storage policy line after a model loads."
Push-Location -LiteralPath $PortableRoot
try {
    & $python @arguments
    if ($LASTEXITCODE -ne 0) { throw "ComfyUI exited with code $LASTEXITCODE" }
}
finally {
    Pop-Location
}
