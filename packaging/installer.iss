; Inno Setup script: wraps dist\ConveyorCapture into ConveyorCapture-Setup-<version>.exe
; Build:  iscc /DAppVersion=0.1.0 packaging\installer.iss

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

#define AppName "Conveyor Capture"
#define DataDir "{commonappdata}\ConveyorCapture"

[Setup]
AppId={{6E1B7C2A-4D1F-4B7E-9C3A-8A51F0C2D9E4}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Conveyor automation
DefaultDirName={autopf}\ConveyorCapture
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=ConveyorCapture-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
UninstallDisplayIcon={app}\ConveyorCapture.exe

[Tasks]
Name: "autostart"; Description: "Start automatically when Windows starts (all users)"; GroupDescription: "Startup:"

[Dirs]
; Config, calibration and logs live here and stay writable for operators.
Name: "{#DataDir}"; Permissions: users-modify
Name: "{#DataDir}\logs"; Permissions: users-modify

[Files]
Source: "..\dist\ConveyorCapture\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\config.example.yaml"; DestDir: "{app}"; Flags: ignoreversion
; Never overwrite a line's tuned config on upgrade.
Source: "..\config.example.yaml"; DestDir: "{#DataDir}"; DestName: "config.yaml"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\docs\SETUP.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\Conveyor Capture"; Filename: "{app}\ConveyorCapture.exe"; Parameters: "--config ""{#DataDir}\config.yaml"""
Name: "{group}\Calibrate capture zone"; Filename: "{app}\conveyor-capture.exe"; Parameters: "--config ""{#DataDir}\config.yaml"" calibrate"
Name: "{group}\Find wireless button key"; Filename: "{app}\conveyor-capture.exe"; Parameters: "probe-key"
Name: "{group}\Self test"; Filename: "{cmd}"; Parameters: "/k ""{app}\conveyor-capture.exe"" selftest"
Name: "{group}\Edit configuration"; Filename: "notepad.exe"; Parameters: """{#DataDir}\config.yaml"""
Name: "{group}\Open log folder"; Filename: "{#DataDir}\logs"
Name: "{commonstartup}\Conveyor Capture"; Filename: "{app}\ConveyorCapture.exe"; Parameters: "--config ""{#DataDir}\config.yaml"""; Tasks: autostart

[Run]
Filename: "{app}\ConveyorCapture.exe"; Parameters: "--config ""{#DataDir}\config.yaml"""; Description: "Start Conveyor Capture now"; Flags: nowait postinstall skipifsilent unchecked
