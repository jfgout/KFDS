; SPDX-License-Identifier: GPL-3.0-or-later
; Copyright (C) 2026 Jean-Francois Gout
; Inno Setup script for the KFDS Windows installer (KFDS-<version>-setup.exe).
; build.ps1 runs it after PyInstaller:
;   ISCC.exe /DAppVersion=3.29 /DSourceDir=<repo>\dist\KFDS packaging\windows\kfds.iss
; Needs Inno Setup 6.3 or newer (https://jrsoftware.org/isinfo.php).

#ifndef AppVersion
  #define AppVersion "0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\KFDS"
#endif
#define AppName "KFDS Lunar Flash Detector"

[Setup]
AppId={{6F3B9C52-0E7A-4C1D-9B8E-5A2F1D7C3E40}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Jean-Francois Gout
AppPublisherURL=https://github.com/jfgout/KFDS
AppSupportURL=https://github.com/jfgout/KFDS/issues
DefaultDirName={autopf}\KFDS
DefaultGroupName=KFDS
DisableProgramGroupPage=yes
; Installs for the current user without administrator rights; the first page
; offers "all users" (which then asks for administrator rights).
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
LicenseFile=..\..\LICENSE
OutputDir=..\..\dist
OutputBaseFilename=KFDS-{#AppVersion}-setup
SetupIconFile=kfds.ico
UninstallDisplayIcon={app}\KFDS.exe
UninstallDisplayName={#AppName} {#AppVersion}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; a new version replaces the old program files completely (settings and events are elsewhere)
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\KFDS.exe"; WorkingDir: "{userdocs}"
Name: "{group}\{cm:UninstallProgram,KFDS}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\KFDS.exe"; WorkingDir: "{userdocs}"; Tasks: desktopicon

[Run]
Filename: "{app}\KFDS.exe"; Description: "{cm:LaunchProgram,KFDS}"; Flags: nowait postinstall skipifsilent
