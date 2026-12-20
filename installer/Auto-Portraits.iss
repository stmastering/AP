[Setup]
AppId={{A4E8C3D2-4F4A-4C8D-9B72-A02026000001}
AppName=Auto-Portraits
AppVersion=1.0.0
AppPublisher=Auto-Portraits
DefaultDirName={localappdata}\Programs\Auto-Portraits
DefaultGroupName=Auto-Portraits
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\installer-output
OutputBaseFilename=Auto-Portraits-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\AP.exe
ArchitecturesInstallIn64BitMode=x64
ArchitecturesAllowed=x64

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"; GroupDescription: "Дополнительные значки:"; Flags: unchecked

[Files]
Source: "..\dist\AP\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Auto-Portraits"; Filename: "{app}\AP.exe"
Name: "{autodesktop}\Auto-Portraits"; Filename: "{app}\AP.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\AP.exe"; Description: "Запустить Auto-Portraits"; Flags: postinstall nowait skipifsilent
