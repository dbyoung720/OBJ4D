unit Libass.Static;
{ libass 0.17.5 静态链接单元 (Delphi 13.2, Win32 + Win64) 字体后端：DirectWrite (Windows 系统自带)。 }

interface

uses Winapi.Windows, Winapi.ActiveX, System.SysUtils, System.Classes, System.Types, System.Math;

type
  ELibassError = class(Exception);

  { ASS 位图（单色 8-bit 覆盖率掩码）
    与 C 结构 struct ass_image 的字段顺序严格一致。
    Color 为 0xRRGGBBAA：低字节是 ASS 的透明度（0 = 不透明，255 = 全透明），
    真正的可见度由 Bitmap 的覆盖率与这个透明度相乘得到。 }
  TAssImage = record
    W, H: Integer;
    Stride: Integer;
    Bitmap: PByte;
    Color: Cardinal;
    DstX, DstY: Integer;
    Next: Pointer;
  end;

  PAssImage = ^TAssImage;

  { libass 渲染器封装 }
  TLibassRenderer = class
  private
    FLibrary       : Pointer;
    FRenderer      : Pointer;
    FTrack         : Pointer;
    FWidth, FHeight: Integer;
    procedure CheckInit;
  public
    constructor Create(AWidth, AHeight: Integer; const AFontsDir: string = '');
    destructor Destroy; override;
    procedure SetFrameSize(AWidth, AHeight: Integer; ADar, ASar: Double);
    procedure SetMargins(ALeft, ATop, ARight, ABottom: Integer);
    procedure AddSubtitle(const ALine: string);
    procedure AddSubtitleBytes(const AData: TBytes);
    procedure ProcessForceStyle;
    function Render(ANowMs: Int64): TList; { TList of PAssImage records }
    { 释放 Render 返回的列表：逐个 Dispose 记录，再 Free 列表本身 }
    class procedure FreeRenderResult(AImages: TList);
    property LibHandle: Pointer read FLibrary;
    property Renderer: Pointer read FRenderer;
    property Track: Pointer read FTrack;
  end;

function LibassVersion: Integer;
function HarfBuzzVersion: string;
function FreeTypeInitError: Integer;
function FreeTypeFontError(const APath: string): Integer;
function TrackEventCount(ATrack: Pointer): Integer;
procedure LibassSetLog(AEnabled: Boolean);
procedure LibassGlobalInit;

implementation

{$IFDEF WIN32}
  {$I obj\link_x86.inc}
  {$I obj\syms_x86.inc}
{$ELSE}
  {$I obj\link_x64.inc}
  {$I obj\syms_x64.inc}
{$ENDIF}

type
  TAllocProc = function(AUser: Pointer; ASize: NativeUInt): Pointer; stdcall;
  TFreeProc  = procedure(AUser: Pointer; APtr: Pointer); stdcall;
  TPrintProc = function(const AText: PAnsiChar; ALen: Integer): Integer; cdecl;

procedure LassInitialize(AAlloc: TAllocProc; AFree: TFreeProc; APrint: TPrintProc; AUser: Pointer); stdcall; {$IFDEF WIN32} external name '_LassInitialize@16' {$ELSE} external name 'LassInitialize' {$ENDIF};
function LassVersion: Cardinal; stdcall; {$IFDEF WIN32} external name '_LassVersion@0' {$ELSE} external name 'LassVersion' {$ENDIF};
function LassHarfBuzzVersion: PAnsiChar; stdcall; {$IFDEF WIN32} external name '_LassHarfBuzzVersion@0' {$ELSE} external name 'LassHarfBuzzVersion' {$ENDIF};
function LassFreeTypeInitProbe: Integer; stdcall; {$IFDEF WIN32} external name '_LassFreeTypeInitProbe@0' {$ELSE} external name 'LassFreeTypeInitProbe' {$ENDIF};
function LassFreeTypeFontProbe(APath: PAnsiChar): Integer; stdcall; {$IFDEF WIN32} external name '_LassFreeTypeFontProbe@4' {$ELSE} external name 'LassFreeTypeFontProbe' {$ENDIF};

procedure LassSetQuiet(AQuiet: Integer); stdcall; {$IFDEF WIN32} external name '_LassSetQuiet@4' {$ELSE} external name 'LassSetQuiet' {$ENDIF};

function LassLibraryInit: Pointer; stdcall; {$IFDEF WIN32} external name '_LassLibraryInit@0' {$ELSE} external name 'LassLibraryInit' {$ENDIF};
procedure LassLibraryDone(ALibrary: Pointer); stdcall; {$IFDEF WIN32} external name '_LassLibraryDone@4' {$ELSE} external name 'LassLibraryDone' {$ENDIF};
procedure LassSetFontsDir(ALibrary: Pointer; APath: PAnsiChar); stdcall;{$IFDEF WIN32} external name '_LassSetFontsDir@8' {$ELSE} external name 'LassSetFontsDir' {$ENDIF};
procedure LassSetExtractFonts(ALibrary: Pointer; AExtract: Integer); stdcall;{$IFDEF WIN32} external name '_LassSetExtractFonts@8' {$ELSE} external name 'LassSetExtractFonts' {$ENDIF};

function LassRendererInit(ALibrary: Pointer): Pointer; stdcall;{$IFDEF WIN32} external name '_LassRendererInit@4' {$ELSE} external name 'LassRendererInit' {$ENDIF};
procedure LassRendererDone(ARenderer: Pointer); stdcall; {$IFDEF WIN32} external name '_LassRendererDone@4' {$ELSE} external name 'LassRendererDone' {$ENDIF};
procedure LassSetFrameSize(ARenderer: Pointer; AW, AH: Integer; ADar, ASar: Double); stdcall; {$IFDEF WIN32} external name '_LassSetFrameSize@28' {$ELSE} external name 'LassSetFrameSize' {$ENDIF};
procedure LassSetFonts(ARenderer: Pointer; ADefaultFont, ADefaultFamily: PAnsiChar; AProvider: Integer); stdcall; {$IFDEF WIN32} external name '_LassSetFonts@16' {$ELSE} external name 'LassSetFonts' {$ENDIF};
procedure LassSetStorageSize(ARenderer: Pointer; AW, AH: Integer); stdcall; {$IFDEF WIN32} external name '_LassSetStorageSize@12' {$ELSE} external name 'LassSetStorageSize' {$ENDIF};
procedure LassSetShaper(ARenderer: Pointer; AShaper: Integer); stdcall; {$IFDEF WIN32} external name '_LassSetShaper@8' {$ELSE} external name 'LassSetShaper' {$ENDIF};
procedure LassSetMargins(ARenderer: Pointer; ALeft, ATop, ARight, ABottom: Integer); stdcall; {$IFDEF WIN32} external name '_LassSetMargins@20' {$ELSE} external name 'LassSetMargins' {$ENDIF};
procedure LassSetUseMargins(ARenderer: Pointer; AUse: Integer); stdcall; {$IFDEF WIN32} external name '_LassSetUseMargins@8' {$ELSE} external name 'LassSetUseMargins' {$ENDIF};

function LassTrackEventCount(ATrack: Pointer): Integer; stdcall; {$IFDEF WIN32} external name '_LassTrackEventCount@4' {$ELSE} external name 'LassTrackEventCount' {$ENDIF};
function LassTrackNew(ALibrary: Pointer): Pointer; stdcall; {$IFDEF WIN32} external name '_LassTrackNew@4' {$ELSE} external name 'LassTrackNew' {$ENDIF};
procedure LassTrackFree(ATrack: Pointer); stdcall; {$IFDEF WIN32} external name '_LassTrackFree@4' {$ELSE} external name 'LassTrackFree' {$ENDIF};
procedure LassProcessData(ATrack: Pointer; AData: PAnsiChar; ALen: NativeUInt); stdcall; {$IFDEF WIN32} external name '_LassProcessData@12' {$ELSE} external name 'LassProcessData' {$ENDIF};
procedure LassProcessForceStyle(ATrack: Pointer); stdcall; {$IFDEF WIN32} external name '_LassProcessForceStyle@4' {$ELSE} external name 'LassProcessForceStyle' {$ENDIF};
function LassRenderFrame(ARenderer, ATrack: Pointer; ANow: Int64; AChange: PInteger): Pointer; stdcall; {$IFDEF WIN32} external name '_LassRenderFrame@20' {$ELSE} external name 'LassRenderFrame' {$ENDIF};

function LassBindWinApi(ALoadLibraryW, AGetProcAddress: Pointer): Integer; stdcall; {$IFDEF WIN32} external name '_LassBindWinApi@8' {$ELSE} external name 'LassBindWinApi' {$ENDIF};

{ ---- COM GUID（DirectWrite 需要） ---- }
var
  IID_IUnknown: TGUID;
{$IFDEF WIN32}
  _IID_IUnknown: TGUID;
{$ENDIF}

procedure InitGuids;
begin
  IID_IUnknown := StringToGUID('{00000000-0000-0000-C000-000000000046}');
{$IFDEF WIN32}
  _IID_IUnknown := IID_IUnknown;
{$ENDIF}
end;

{ ---- CRT allocator: routes to Delphi memory manager ---- }
function DelphiAlloc(AUser: Pointer; ASize: NativeUInt): Pointer; stdcall;
begin
  Result := HeapAlloc(GetProcessHeap, 0, ASize);
end;

procedure DelphiFree(AUser: Pointer; APtr: Pointer); stdcall;
begin
  if APtr <> nil then HeapFree(GetProcessHeap, 0, APtr);
end;

function DelphiPrint(const AText: PAnsiChar; ALen: Integer): Integer; cdecl;
var
  S: AnsiString;
begin
  Result := ALen;
  if (AText = nil) or (ALen <= 0) then Exit;
  SetLength(S, ALen);
  Move(AText^, S[1], ALen);
  { GUI 程序没有控制台，直接 WriteLn 会抛 EInOutError 并穿透到 C 回调里 }
  if IsConsole then WriteLn(S);
end;

var
  GInitialized: Boolean = False;

procedure LibassGlobalInit;
begin
  if GInitialized then Exit;
  CoInitialize(nil);
  if LassBindWinApi(@LoadLibraryW, @GetProcAddress) = 0 then raise ELibassError.Create('libass: 无法解析 Windows API 入口');
  InitGuids;
  LassInitialize(@DelphiAlloc, @DelphiFree, @DelphiPrint, nil);
  GInitialized := True;
end;

function LibassVersion: Integer;
begin
  Result := LassVersion;
end;

procedure LibassSetLog(AEnabled: Boolean);
begin
  LassSetQuiet(IfThen(AEnabled, 0, 1));
end;

function HarfBuzzVersion: string;
begin
  Result := UTF8ToString(LassHarfBuzzVersion);
end;

function FreeTypeInitError: Integer;
begin
  Result := LassFreeTypeInitProbe;
end;

function FreeTypeFontError(const APath: string): Integer;
var
  P: AnsiString;
begin
  P      := UTF8Encode(APath);
  Result := LassFreeTypeFontProbe(PAnsiChar(P));
end;

function TrackEventCount(ATrack: Pointer): Integer;
begin
  Result := LassTrackEventCount(ATrack);
end;

{ ---- TLibassRenderer ---- }

constructor TLibassRenderer.Create(AWidth, AHeight: Integer; const AFontsDir: string);
var
  DirUtf8: AnsiString;
  P      : PAnsiChar;
begin
  inherited Create;
  LibassGlobalInit;
  FWidth   := AWidth;
  FHeight  := AHeight;
  FLibrary := LassLibraryInit;
  if FLibrary = nil then raise ELibassError.Create('ass_library_init failed');

  if AFontsDir <> '' then
  begin
    DirUtf8 := UTF8Encode(AFontsDir);
    P       := PAnsiChar(DirUtf8);
    LassSetFontsDir(FLibrary, P);
  end;
  LassSetExtractFonts(FLibrary, 1);

  FRenderer := LassRendererInit(FLibrary);
  if FRenderer = nil then
  begin
    LassLibraryDone(FLibrary);
    FLibrary := nil;
    raise ELibassError.Create('ass_renderer_init failed');
  end;
  { ASS_SHAPING_SIMPLE = 0; FriBidi handles bidi, glyphs come from FreeType }
  LassSetShaper(FRenderer, 0);
  LassSetFrameSize(FRenderer, FWidth, FHeight, 1.0, 1.0);
  { AUTODETECT selects DirectWrite on Windows in this build }
  LassSetFonts(FRenderer, nil, nil, 1);
  LassSetStorageSize(FRenderer, FWidth, FHeight);

  FTrack := LassTrackNew(FLibrary);
  if FTrack = nil then raise ELibassError.Create('ass_new_track failed');
end;

destructor TLibassRenderer.Destroy;
begin
  if FTrack <> nil then LassTrackFree(FTrack);
  if FRenderer <> nil then LassRendererDone(FRenderer);
  if FLibrary <> nil then LassLibraryDone(FLibrary);
  inherited Destroy;
end;

procedure TLibassRenderer.CheckInit;
begin
  if FTrack = nil then raise ELibassError.Create('renderer not initialized');
end;

procedure TLibassRenderer.SetFrameSize(AWidth, AHeight: Integer; ADar, ASar: Double);
begin
  FWidth  := AWidth;
  FHeight := AHeight;
  LassSetFrameSize(FRenderer, AWidth, AHeight, ADar, ASar);
  LassSetStorageSize(FRenderer, AWidth, AHeight);
end;

procedure TLibassRenderer.SetMargins(ALeft, ATop, ARight, ABottom: Integer);
begin
  LassSetMargins(FRenderer, ALeft, ATop, ARight, ABottom);
end;

procedure TLibassRenderer.AddSubtitle(const ALine: string);
var
  B: TBytes;
begin
  CheckInit;
  B := TEncoding.UTF8.GetBytes(ALine + #10);
  LassProcessData(FTrack, PAnsiChar(@B[0]), Length(B));
end;

procedure TLibassRenderer.AddSubtitleBytes(const AData: TBytes);
begin
  CheckInit;
  if Length(AData) > 0 then LassProcessData(FTrack, PAnsiChar(@AData[0]), Length(AData));
end;

procedure TLibassRenderer.ProcessForceStyle;
begin
  CheckInit;
  LassProcessForceStyle(FTrack);
end;

function TLibassRenderer.Render(ANowMs: Int64): TList;
var
  Img   : Pointer;
  Rec   : PAssImage;
  Item  : PAssImage;
  Change: Integer;
begin
  Result := TList.Create;
  CheckInit;
  Img := LassRenderFrame(FRenderer, FTrack, ANowMs, @Change);
  while Img <> nil do
  begin
    Rec := PAssImage(Img);
    New(Item);
    Item^ := Rec^;
    Result.Add(Item);
    Img := Rec^.Next;
  end;
end;

class procedure TLibassRenderer.FreeRenderResult(AImages: TList);
var
  I: Integer;
begin
  if AImages = nil then Exit;
  
  for I := 0 to AImages.Count - 1 do Dispose(PAssImage(AImages[I]));
  AImages.Free;
end;

end.
