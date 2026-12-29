[CmdletBinding()]
param(
    [string]$PortableRoot = (Join-Path $env:USERPROFILE 'Downloads\ComfyUI-Setup\ComfyUI_windows_portable'),
    [string[]]$ExtraModelPathsConfig = @(),
    [string[]]$ComfyArguments = @()
)

$ErrorActionPreference = 'Stop'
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
Push-Location -LiteralPath $PortableRoot
try {
    & $python @arguments
    if ($LASTEXITCODE -ne 0) { throw "ComfyUI exited with code $LASTEXITCODE" }
}
finally {
    Pop-Location
}
