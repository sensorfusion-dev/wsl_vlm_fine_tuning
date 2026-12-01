param(
    [string]$DistroName = "vlm-finetune",
    [string]$OutputPath = "D:\wsl\vlm-finetune-export.vhdx"
)

$ErrorActionPreference = "Stop"

$outDir = Split-Path -Parent $OutputPath
if ($outDir -and -not (Test-Path $outDir)) {
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}

Write-Host "Shutting down WSL before export..." -ForegroundColor Cyan
wsl --shutdown

Write-Host "Exporting '$DistroName' to '$OutputPath' (VHDX format)..." -ForegroundColor Cyan
wsl --export $DistroName $OutputPath --vhd

Write-Host "Export complete: $OutputPath" -ForegroundColor Green
Write-Host "Copy this file (and wslconfig.example) to your second machine and run scripts/import_wsl.ps1."
