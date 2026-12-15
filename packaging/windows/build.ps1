# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Jean-Francois Gout
<#
Builds the KFDS Windows installer: dist\KFDS-<version>-setup.exe (and the program folder dist\KFDS).

    powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1
    powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1 -SdkDir C:\path\to\sdk-dlls

Needs Python 3.10-3.13 (64-bit) and Inno Setup 6.3+ (for the installer; without
it, only the program folder is built). Creates its own virtual environment in
build\venv-win with the exact packages of requirements-build.txt, runs the
detector tests, then PyInstaller, then Inno Setup.

-InstallerOnly: only run Inno Setup on the program already built in dist\KFDS.
-Iscc <path>: Inno Setup's ISCC.exe, if it is not found automatically (it is
looked for on the PATH, in "Inno Setup*" folders of Program Files and
%LOCALAPPDATA%\Programs, and in Windows' list of installed programs).

-SdkDir: a folder with camera SDK DLLs (ASICamera2.dll, qhyccd.dll and the DLLs
it needs) to include in the program. Only do this if their licences allow you
to distribute them; otherwise users install the SDKs and KFDS finds them, or
they point to them with "Locate the ... SDK" in the start window.
#>
param(
    [string]$Python = "",
    [string]$SdkDir = "",
    [string]$Iscc = "",          # full path of ISCC.exe, if Inno Setup is not found automatically
    [switch]$SkipTests,
    [switch]$InstallerOnly       # only make the installer from an existing dist\KFDS
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Root

function Run($exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$exe $($arguments -join ' ') failed (exit $LASTEXITCODE)" }
}

function Find-Iscc {
    $cmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $roots = @(${env:ProgramFiles(x86)}, $env:ProgramFiles, (Join-Path $env:LOCALAPPDATA "Programs")) | Where-Object { $_ }
    foreach ($root in $roots) {
        $dirs = Get-ChildItem -Path $root -Directory -Filter "Inno Setup*" -ErrorAction SilentlyContinue |
                Sort-Object Name -Descending
        foreach ($d in $dirs) {
            $p = Join-Path $d.FullName "ISCC.exe"
            if (Test-Path $p) { return $p }
        }
    }
    $keys = @("HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*",
              "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*",
              "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*")
    foreach ($k in $keys) {
        $apps = Get-ItemProperty $k -ErrorAction SilentlyContinue |
                Where-Object { $_.DisplayName -like "Inno Setup*" -and $_.InstallLocation }
        foreach ($a in $apps) {
            $p = Join-Path $a.InstallLocation "ISCC.exe"
            if (Test-Path $p) { return $p }
        }
    }
    return $null
}

function Make-Installer {
    $version = (Select-String -Path "detector\lunar_viewer.py" -Pattern "APP_VERSION = '([^']+)'").Matches[0].Groups[1].Value
    if (-not (Test-Path "dist\KFDS\KFDS.exe")) { throw "dist\KFDS\KFDS.exe not found: run the build without -InstallerOnly first." }
    $compiler = if ($Iscc) { $Iscc } else { Find-Iscc }
    if (-not $compiler -or -not (Test-Path $compiler)) {
        Write-Warning ("Inno Setup's ISCC.exe was not found: the program is in dist\KFDS (KFDS.exe), but no installer was made. " +
                       "If Inno Setup is installed, run again with its path, e.g.:  build.bat -InstallerOnly -Iscc ""C:\path\to\ISCC.exe""")
        return
    }
    Write-Host "Making the installer with $compiler"
    Run $compiler @("/DAppVersion=$version", "/DSourceDir=$Root\dist\KFDS", "packaging\windows\kfds.iss")
    Write-Host "Installer: $Root\dist\KFDS-$version-setup.exe"
}

if ($InstallerOnly) { Make-Installer; exit 0 }

# Python: -Python, else a 3.10-3.13 the "py" launcher knows (3.12 preferred), else "python" on the PATH
# (the Microsoft Store Python has no "py" launcher; its "python" works)
$py = $null
if ($Python) { $py = @($Python) }
elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $saved = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    foreach ($v in @("3.12", "3.13", "3.11", "3.10")) {
        & py "-$v" -c "import sys" *> $null
        if ($LASTEXITCODE -eq 0) { $py = @("py", "-$v"); break }
    }
    $ErrorActionPreference = $saved
}
if (-not $py) { $py = @("python") }
$saved = $ErrorActionPreference; $ErrorActionPreference = "Continue"
$ver = & $py[0] @($py | Select-Object -Skip 1) -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
$ErrorActionPreference = $saved
if (-not $ver) { throw "Python not found. Install Python 3.12 (64-bit) from python.org, then run this again." }
if ([version]$ver -lt [version]"3.10" -or [version]$ver -gt [version]"3.13") {
    throw "Python $ver found; KFDS's build needs Python 3.10 to 3.13 (64-bit)."
}
Write-Host "Using Python $ver ($($py -join ' '))"

$venv = Join-Path $Root "build\venv-win"
$vpy = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $vpy)) {
    Write-Host "Creating $venv with $($py -join ' ')"
    $pyArgs = @()
    if ($py.Count -gt 1) { $pyArgs = $py[1..($py.Count - 1)] }
    Run $py[0] ($pyArgs + @("-m", "venv", $venv))
}
Run $vpy @("-m", "pip", "install", "--upgrade", "pip")
Run $vpy @("-m", "pip", "install", "-r", "packaging\windows\requirements-build.txt")

if (-not $SkipTests) {
    Write-Host "Running the detector tests"
    Push-Location detector
    try { Run $vpy @("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests") } finally { Pop-Location }
}

if ($SdkDir) { $env:KFDS_SDK_DIR = (Resolve-Path $SdkDir).Path; Write-Host "Including SDK DLLs from $env:KFDS_SDK_DIR" }
Run $vpy @("-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", "dist", "--workpath", "build\pyinstaller",
           "packaging\windows\kfds.spec")

Make-Installer
