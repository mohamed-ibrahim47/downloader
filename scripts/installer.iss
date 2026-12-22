; Inno Setup script: wraps the PyInstaller folder into one Downloader-Setup-<version>.exe.
; Build the exe first (scripts\build_exe.ps1), then:
;   ISCC.exe /DAppVersion=1.0.0 /DDistDir=<build>\dist\downloader /O<output dir> scripts\installer.iss
; The app keeps its data in %LOCALAPPDATA%\Downloader, never next to the exe, so it can live in
; Program Files. Uninstalling leaves that data alone: reinstalling brings the list and settings back.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef DistDir
  #define DistDir AddBackslash(SourcePath) + "..\build\dist\downloader"
#endif

[Setup]
; Never change AppId: Windows uses it to find the installed copy for upgrades and uninstall.
AppId={{DC9D01DC-41E0-47FC-9E96-037C5A8E1306}
AppName=Downloader
AppVersion={#AppVersion}
AppVerName=Downloader {#AppVersion}
AppPublisher=Mohamed Ibrahim
AppPublisherURL=https://github.com/mohamed-ibrahim47/downloader
AppSupportURL=https://github.com/mohamed-ibrahim47/downloader/issues
DefaultDirName={autopf}\Downloader
DefaultGroupName=Downloader
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
; All users by default (asks for admin); /CURRENTUSER on the command line installs without it.
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputBaseFilename=Downloader-Setup-{#AppVersion}
SetupIconFile=..\downloader\ui\assets\app.ico
UninstallDisplayIcon={app}\downloader.exe
UninstallDisplayName=Downloader
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; Closes a running Downloader before replacing its files on an upgrade.
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Downloader"; Filename: "{app}\downloader.exe"
Name: "{autodesktop}\Downloader"; Filename: "{app}\downloader.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\downloader.exe"; Description: "{cm:LaunchProgram,Downloader}"; Flags: nowait postinstall skipifsilent
