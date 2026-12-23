#ifndef Tier
  #define Tier "lite"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\armor-labeler-lite"
#endif
#ifndef OutDir
  #define OutDir "..\..\release\windows-lite"
#endif

[Setup]
AppId={{8D6B2A1E-5B90-4A3F-A52C-9E38B90F1201}-{#Tier}
AppName=Armor Labeler v2 ({#Tier})
AppVersion=2.0.0
DefaultDirName={autopf}\ArmorLabelerV2-{#Tier}
DefaultGroupName=Armor Labeler v2
OutputDir={#OutDir}
OutputBaseFilename=Armor-Labeler-v2.0.0-{#Tier}-win64-setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Armor Labeler v2 ({#Tier})"; Filename: "{app}\armor-labeler-{#Tier}.exe"
Name: "{autodesktop}\Armor Labeler v2 ({#Tier})"; Filename: "{app}\armor-labeler-{#Tier}.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"
