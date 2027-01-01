<#
.SYNOPSIS
    Build the ACDSO per-user Windows MSI installer using WiX v5.
.DESCRIPTION
    Strictly enforces Zero-Touch PATH safety: verifies zero <Environment> PATH tags
    in acdso.wxs before compiling, stages the bundle via packaging/build_bundle.py,
    compiles ACDSO-<Version>-win-x64.msi with WiX v5, and audits the compiled MSI.
#>
[CmdletBinding()]
param(
    [string]$Version = "2.1.0",
    [string]$PythonExe = "",
    [string]$RuntimeDir = "",
    [string]$WixExe = "",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$WxsPath = Join-Path $PSScriptRoot "acdso.wxs"
if (-not $OutputDir) {
    $OutputDir = Join-Path $RepoRoot "dist\installers"
}
$StageDir = Join-Path $RepoRoot "dist\bundle\windows-x64"

# 1. Fail-closed Zero-Touch PATH static audit on acdso.wxs
$wxsContent = Get-Content -Path $WxsPath -Raw -Encoding UTF8
if ($wxsContent -match "<\s*Environment\b") {
    throw "SECURITY VIOLATION: <Environment> tag detected in $WxsPath. Zero-Touch PATH invariant forbids modifying PATH!"
}
if ($wxsContent -notmatch 'Id="BootstrapAcdsoDeps"') {
    throw "INVARIANT VIOLATION: BootstrapAcdsoDeps custom action missing from $WxsPath."
}
if ($wxsContent -notmatch 'Id="LaunchAcdsoWebUI"') {
    throw "INVARIANT VIOLATION: LaunchAcdsoWebUI custom action missing from $WxsPath."
}

# 2. Resolve Python executable (process-scoped, never mutates PATH)
if (-not $PythonExe) {
    $candidates = @(
        (Join-Path $env:TEMP "acdso_v311\Scripts\python.exe"),
        (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
        "python.exe"
    )
    foreach ($c in $candidates) {
        if ((Test-Path $c) -or (Get-Command $c -ErrorAction SilentlyContinue)) {
            $PythonExe = $c
            break
        }
    }
}
if (-not $PythonExe) {
    throw "Could not locate Python executable. Pass -PythonExe."
}

# 3. Ensure native Rust launchers (CLI + zero-console GUI) are built
$LauncherExe = Join-Path $RepoRoot "target\release\acdso-launcher.exe"
$GuiLauncherExe = Join-Path $RepoRoot "target\release\acdso-gui.exe"
if (-not (Test-Path $LauncherExe) -or -not (Test-Path $GuiLauncherExe)) {
    Write-Host "[build_msi] Building acdso-launcher & acdso-gui (release)..."
    Push-Location $RepoRoot
    try {
        cargo build --release -p acdso-launcher
        if ($LASTEXITCODE -ne 0) { throw "cargo build -p acdso-launcher failed" }
    } finally {
        Pop-Location
    }
}

# 4. Stage distribution bundle
Write-Host "[build_msi] Staging bundle into $StageDir ..."
$bundleArgs = @("-B", (Join-Path $RepoRoot "packaging\build_bundle.py"), "--output", $StageDir, "--launcher", $LauncherExe)
if ($RuntimeDir) {
    $bundleArgs += @("--runtime-dir", $RuntimeDir)
}
& $PythonExe @bundleArgs
if ($LASTEXITCODE -ne 0) { throw "build_bundle.py failed with exit $LASTEXITCODE" }

# 5. Resolve WiX v5 CLI
if (-not $WixExe) {
    $wixCmd = Get-Command wix -ErrorAction SilentlyContinue
    if ($wixCmd) {
        $WixExe = $wixCmd.Source
    } elseif (Test-Path (Join-Path $env:TEMP "wix_tool\wix.exe")) {
        $WixExe = Join-Path $env:TEMP "wix_tool\wix.exe"
    }
}
if (-not $WixExe -or -not (Test-Path $WixExe)) {
    throw "WiX v5 CLI not found. Install via: dotnet tool install --tool-path `"$env:TEMP\wix_tool`" wix --add-source https://api.nuget.org/v3/index.json"
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$MsiOut = Join-Path $OutputDir "ACDSO-$Version-win-x64.msi"
$PdbOut = Join-Path $OutputDir "ACDSO-$Version-win-x64.wixpdb"

# 6. Resolve WixToolset.UI.wixext/5.0.2 DLL directly (avoids blocking NuGet CLI probes)
$UiExtArg = ""
$globalExtDll = Join-Path $env:USERPROFILE ".wix\extensions\WixToolset.UI.wixext\5.0.2\wixext5\WixToolset.UI.wixext.dll"
if (Test-Path $globalExtDll) {
    $UiExtArg = "WixToolset.UI.wixext/5.0.2"
} else {
    $extDir = Join-Path $env:TEMP "wix5_ui_ext_502"
    $dllPath = Join-Path $extDir "wixext5\WixToolset.UI.wixext.dll"
    if (-not (Test-Path $dllPath)) {
        New-Item -ItemType Directory -Force -Path $extDir | Out-Null
        $nupkg = Join-Path $extDir "WixToolset.UI.wixext.5.0.2.nupkg"
        $ProgressPreference = "SilentlyContinue"
        Invoke-WebRequest -Uri "https://api.nuget.org/v3-flatcontainer/wixtoolset.ui.wixext/5.0.2/wixtoolset.ui.wixext.5.0.2.nupkg" -OutFile $nupkg -UseBasicParsing -TimeoutSec 30
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        if (Test-Path (Join-Path $extDir "wixext5")) { Remove-Item (Join-Path $extDir "wixext5") -Recurse -Force }
        [System.IO.Compression.ZipFile]::ExtractToDirectory($nupkg, $extDir)
    }
    $UiExtArg = $dllPath
}

Write-Host "[build_msi] Compiling MSI -> $MsiOut (ext=$UiExtArg)"
& $WixExe build $WxsPath `
    -ext $UiExtArg `
    -arch x64 `
    -d "ProductVersion=$Version" `
    -d "StageDir=$StageDir" `
    -pdb $PdbOut `
    -o $MsiOut
if ($LASTEXITCODE -ne 0) {
    throw "wix build failed with exit code $LASTEXITCODE"
}

if (-not (Test-Path $MsiOut)) {
    throw "Expected MSI output missing: $MsiOut"
}
$sizeMb = [math]::Round((Get-Item $MsiOut).Length / 1MB, 2)
Write-Host "[build_msi] SUCCESS: $MsiOut ($sizeMb MB)"
