; CutCat Studio Windows Installer Script (Inno Setup 6)
; Build with: ISCC.exe packaging\CutCatSetup.iss /DMyAppVersion=0.9.0-beta.9 /DSourceDir=dist\LumenEdit-Draft

#ifndef MyAppVersion
  #define MyAppVersion "0.9.0-beta.9"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\LumenEdit-Draft"
#endif

[Setup]
AppId={{8D7E4A1B-6C32-4F52-9C7A-09B4B2811E3A}
AppName=CutCat Studio
AppVersion={#MyAppVersion}
AppPublisher=CutCat Studio
DefaultDirName={autopf}\CutCat Studio
DefaultGroupName=CutCat Studio
DisableProgramGroupPage=yes
OutputDir=..\dist\installer
OutputBaseFilename=CutCat-Studio-Setup-{#MyAppVersion}-x64
SetupIconFile=..\lumen\assets\app\cutcat.ico
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
ChangesAssociations=yes
WizardStyle=modern

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Default.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\CutCat Studio"; Filename: "{app}\LumenEdit-Draft.exe"
Name: "{autodesktop}\CutCat Studio"; Filename: "{app}\LumenEdit-Draft.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.lumen"; ValueType: string; ValueName: ""; ValueData: "CutCat.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\CutCat.Project"; ValueType: string; ValueName: ""; ValueData: "CutCat Studio Project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\CutCat.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\LumenEdit-Draft.exe,0"
Root: HKA; Subkey: "Software\Classes\CutCat.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\LumenEdit-Draft.exe"" ""%1"""

[Run]
Filename: "{app}\LumenEdit-Draft.exe"; Description: "Launch CutCat Studio"; Flags: nowait postinstall skipifsilent
