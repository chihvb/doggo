; The installer. Built by packaging/build_app.py, which passes AppVersion, Source and Out.
#define AppName "Doggo"

[Setup]
AppId={{B838E78A-C6F7-43E2-BF39-FDA7E720EB7C}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
; For this Windows user only, so no administrator is needed.
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
AppMutex=DoggoIsOpen
CloseApplications=no
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=4
SetupIconFile={#Source}\_internal\assets\doggo_icon.ico
UninstallDisplayIcon={app}\{#AppName}.exe
WizardStyle=modern
OutputDir={#Out}
OutputBaseFilename={#AppName}-Setup-{#AppVersion}

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; An older version's parts must not mix with the new ones. What the person made is in another folder.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#Source}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppName}.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppName}.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppName}.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Folder: String;
begin
  if CurUninstallStep <> usPostUninstall then
    exit;
  Folder := ExpandConstant('{localappdata}\Doggo');
  if DirExists(Folder) then
    if SuppressibleMsgBox('Also delete what Doggo kept on this PC?' + #13#10 + 'These are your saved Gemini keys, his memory, and logs with pictures of your screen.' + #13#10#13#10 + Folder,
      mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
      DelTree(Folder, True, True, True);
end;
