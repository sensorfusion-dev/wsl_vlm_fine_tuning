param(
    [string]$DistroName = "vlm-finetune",
    [string]$InstallDir = "D:\wsl\vlm-finetune",
    [string]$VhdxPath = "D:\wsl\vlm-finetune-export.vhdx",
    [switch]$ApplyWslConfig
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $VhdxPath)) {
    throw "VHDX file not found: $VhdxPath"
}

if (-not (Test-Path $InstallDir)) {
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
}

if ($ApplyWslConfig) {
    $repoRoot = Split-Path -Parent $PSScriptRoot
    $exampleCfg = Join-Path $repoRoot "wslconfig.example"
    $targetCfg = Join-Path $env:USERPROFILE ".wslconfig"
    if (Test-Path $targetCfg) {
        Copy-Item $targetCfg "$targetCfg.bak" -Force
        Write-Host "Backed up existing .wslconfig to $targetCfg.bak" -ForegroundColor Yellow
    }
    Copy-Item $exampleCfg $targetCfg -Force
    Write-Host "Applied $exampleCfg to $targetCfg" -ForegroundColor Green
}

Write-Host "Note: If using an eGPU, ensure it is plugged in and authorized BEFORE launching WSL." -ForegroundColor Yellow
wsl --shutdown

Write-Host "Importing '$DistroName' into '$InstallDir' from '$VhdxPath'..." -ForegroundColor Cyan
wsl --import $DistroName $InstallDir $VhdxPath --vhd

Write-Host "Import complete! Launch with: wsl -d $DistroName" -ForegroundColor Green
Write-Host "Verify GPU inside WSL with: wsl -d $DistroName -- nvidia-smi"
