<#
.SYNOPSIS
    Build Windows 10/11 Lite or Full distributions (portable .zip + optional Inno Setup .exe).
.EXAMPLE
    .\packaging\windows\build_windows.ps1 -Tier lite
    .\packaging\windows\build_windows.ps1 -Tier full
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("lite", "full")]
    [string]$Tier
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Spec = Join-Path $Root "packaging\pyinstaller\armor_labeler_$Tier.spec"
$DistName = "armor-labeler-$Tier"
$OutDir = Join-Path $Root "release\windows-$Tier"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "=== [1/3] Running PyInstaller ($Tier) ==="
pyinstaller --noconfirm --clean `
    --distpath (Join-Path $Root "dist") `
    --workpath (Join-Path $Root "build\$Tier") `
    $Spec

$BundleDir = Join-Path $Root "dist\$DistName"
$ExePath = Join-Path $BundleDir "$DistName.exe"

Write-Host "=== [2/3] Smoke-testing frozen Windows executable ==="
$env:QT_QPA_PLATFORM = "offscreen"
& $ExePath --smoke-test
Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue

Write-Host "=== [3/3] Creating portable .zip archive ==="
$ZipPath = Join-Path $OutDir "Armor-Labeler-v2.0.0-$Tier-win64-portable.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
Compress-Archive -Path $BundleDir -DestinationPath $ZipPath

# Build Inno Setup installer if ISCC.exe is available on PATH
$Iscc = Get-Command iscc -ErrorAction SilentlyContinue
if ($Iscc) {
    & $Iscc.Source "/DTier=$Tier" "/DSourceDir=$BundleDir" "/DOutDir=$OutDir" (Join-Path $PSScriptRoot "installer.iss")
}

$HashTargets = Get-ChildItem -Path $OutDir -File | Where-Object { $_.Name -ne "SHA256SUMS" }
$HashTargets | Get-FileHash -Algorithm SHA256 |
    ForEach-Object { "$($_.Hash.ToLower())  $(Split-Path $_.Path -Leaf)" } |
    Set-Content -Encoding UTF8 (Join-Path $OutDir "SHA256SUMS")

Write-Host "=== Windows ($Tier) artifacts ready in $OutDir ==="
