unit PdfiumLib;
{
  PDFium for Delphi ： 面向对象的封装层。
  通过 pdfium.dll 暴露的纯虚表接口工作，支持 Win32 / Win64，DLL 为静态 CRT（/MT）。
  用法：
  FPdf := TPdfium.Create;
  FDoc := FPdf.LoadDocument('a.pdf');
  FPage := FDoc.LoadPage(0);
  FPage.RenderToBitmap(Image1.Picture.Bitmap, 144);
}

interface

uses Winapi.Windows, System.SysUtils, System.Classes, System.Generics.Collections, Vcl.Graphics, PdfiumLib.Types, PdfiumLib.Api;

type
  EPdfiumError = class(Exception);
  TPdfium      = class;
  TPdfDocument = class;
  TPdfPage     = class;
  TPdfTextPage = class;

  // 书签条目（已扁平化，可直接按 Level 缩进显示）
  TPdfBookmarkItem = record
    Title: string;
    PageIndex: Integer;
    Level: Integer;
  end;

  TPdfBookmarks = TArray<TPdfBookmarkItem>;

  // 链接条目
  TPdfLinkItem = record
    Rect: TPdfRectF;
    Url: string;
    // < 外部链接地址，内部跳转时为空
    DestPage: Integer;
    // < 内部跳转目标页，-1 表示无
  end;

  TPdfLinks = TArray<TPdfLinkItem>;

  // 表单字段
  TPdfFormField = record
    Name: string;
    Value: string;
    FieldType: Integer;
    PageIndex: Integer;
    Rect: TPdfRectF;
  end;

  TPdfFormFields = TArray<TPdfFormField>;

  // 库实例（工厂）。进程内建议只创建一个。
  TPdfium = class
  private
    FLibHandle : THandle;
    FCreateProc: function(AApiVersion: Integer): Pointer; cdecl;
    FIntf      : Pointer;
    FVtbl      : PPdfiumVtbl;
    FDocuments : TList<TPdfDocument>;
    function GetBuildInfo: string;
    function GetLastError: Integer;
    function GetSdkVersion: Integer;
  public
    constructor Create(const ADllName: string = PDFIUM_DLL_NAME);
    destructor Destroy; override;

    // 打开磁盘文件；失败返回 nil，可用 LastError 查询原因
    function LoadDocument(const AFileName: string; const APassword: string = ''): TPdfDocument;

    // 从流加载（会把流内容读入内存，文档生命周期内保有副本）
    function LoadDocumentFromStream(AStream: TStream; const APassword: string = ''): TPdfDocument;

    // 从内存加载
    function LoadDocumentFromMemory(AData: Pointer; ASize: Integer; const APassword: string = ''): TPdfDocument;

    // 错误码说明文本
    class function ErrorText(AError: Integer): string;

    property BuildInfo: string read GetBuildInfo;
    property SdkVersion: Integer read GetSdkVersion;
    property LastError: Integer read GetLastError;
  end;

  // PDF 文档
  TPdfDocument = class
  private
    FOwner: TPdfium;
    FIntf : Pointer;
    FVtbl : PPdfDocumentVtbl;
    FPages: TList<TPdfPage>;
    procedure UnregisterPage(APage: TPdfPage);
    function ReadBookmarkTitle(AIndex: Integer; out AInfo: TPdfBookmarkInfo): string;
  public
    constructor Create(AOwner: TPdfium; AIntf: Pointer);
    destructor Destroy; override;

    function PageCount: Integer;
    function PageSize(AIndex: Integer; out ASize: TPdfSizeF): Boolean;
    function LoadPage(AIndex: Integer): TPdfPage;

    function MetaText(const ATag: string): string;
    function Title: string;
    function Author: string;
    function Subject: string;
    function Keywords: string;
    function Creator: string;
    function Producer: string;

    function IsEncrypted: Boolean;
    function FileVersion: Integer;
    // < 14 表示 PDF 1.4，0 表示未知
    function PageMode: Integer;
    function Permissions: Cardinal;

    function Bookmarks: TPdfBookmarks;
    function FindText(const AText: string; out APage, ACharIndex, ACharCount: Integer; AStartPage: Integer = 0; AFlags: Integer = 0): Integer;

    // 保存为新的 PDF 文件（完整重写；表单修改后调用即可生效）
    function SaveToFile(const AFileName: string): Boolean;
    function SaveToBuffer: TBytes;

    // 文档是否含可交互表单
    function HasForm: Boolean;
    function FormFields: TPdfFormFields;
    function SetFormFieldValue(const AName, AValue: string): Boolean;
    function SetFormFieldChecked(const AName: string; AChecked: Boolean): Boolean;
  end;

  // 单个页面。文档释放后本对象自动失效。
  TPdfPage = class
  private
    FDocument : TPdfDocument;
    FIntf     : Pointer;
    FVtbl     : PPdfPageVtbl;
    FIndex    : Integer;
    FWidth    : Single;
    FHeight   : Single;
    FTextPages: TList<TPdfTextPage>;
    procedure UnregisterTextPage(ATextPage: TPdfTextPage);
  public
    constructor Create(ADocument: TPdfDocument; AIntf: Pointer; AIndex: Integer);
    destructor Destroy; override;

    // 渲染到 TBitmap（pf32bit，BGRA）。ADPI 为 72 时 1 点 = 1 像素，144 即 2 倍放大。
    function RenderToBitmap(ABitmap: TBitmap; ADPI: Integer = 96; ARotate: Integer = 0; AFlags: Integer = PRF_ANNOT; AWithForm: Boolean = True): Boolean;

    // 渲染到调用方提供的像素缓冲区（BGRA，stride = 宽 * 4）
    function RenderToBuffer(ABuffer: Pointer; AWidth, AHeight, AStride: Integer; ARotate: Integer = 0; AFlags: Integer = PRF_ANNOT; AWithForm: Boolean = True): Boolean;

    function CreateTextPage: TPdfTextPage;
    // 提取整页文本（便捷方法）
    function Text: string;

    function Links: TPdfLinks;
    function AnnotCount: Integer;
    function AnnotType(AIndex: Integer): string;
    function BoundingBox: TPdfRectF;

    function GetRotation: Integer;
    procedure SetRotation(AValue: Integer);

    // 页面坐标转设备坐标（按 AWidth/AHeight 的渲染尺寸）
    function PageToDevice(APageX, APageY: Single; AWidth, AHeight, ARotate: Integer; out ADevX, ADevY: Integer): Boolean;
    // 设备坐标转页面坐标
    function DeviceToPage(ADevX, ADevY: Integer; AWidth, AHeight, ARotate: Integer; out APageX, APageY: Single): Boolean;

    property Index: Integer read FIndex;
    property Width: Single read FWidth;
    // < 页面宽（点）
    property Height: Single read FHeight;
    // < 页面高（点）
    property Document: TPdfDocument read FDocument;
  end;

  // 页面文本层
  TPdfTextPage = class
  private
    FOwner: TPdfPage;
    FIntf : Pointer;
    FVtbl : PPdfTextPageVtbl;
    function GetCharCount: Integer;
  public
    constructor Create(AOwner: TPdfPage; AIntf: Pointer);
    destructor Destroy; override;

    function GetText(AStart, ACount: Integer): string;
    function GetBoundedText(const ARect: TPdfRectF): string;
    function CharBox(AIndex: Integer; out ARect: TPdfRectF): Boolean;
    function CharIndexAtPos(AX, AY: Single; ATolX: Single = 2; ATolY: Single = 2): Integer;

    // 查找文本，从 AStartIndex 开始，找到返回 True 并输出起点与长度
    function Search(const AText: string; AStartIndex: Integer; AFlags: Integer; out AFoundIndex, AFoundCount: Integer): Boolean;

    // 取文字高亮矩形（用于绘制搜索结果底色）
    function HighlightRects(AStart, ACount: Integer): TArray<TPdfRectF>;

    property CharCount: Integer read GetCharCount;
  end;

implementation

const
  GROW_START = 256;
  GROW_LIMIT = 65536;

  // 用"猜测 + 翻倍重试"的方式读取变长 UTF-16 字符串
type
  TPdfWideReader = reference to function(ABuf: PWideChar; ABufLen: Integer): Integer;

function ReadWideString(AReader: TPdfWideReader): string;
var
  Cap, Got: Integer;
  Buf     : array of WideChar;
begin
  Result := '';
  Cap    := GROW_START;
  while Cap <= GROW_LIMIT do
  begin
    SetLength(Buf, Cap);
    Buf[0] := #0;
    Got    := AReader(PWideChar(Buf), Cap);
    if Got <= 0 then Exit('');
    if StrLen(PWideChar(Buf)) < Cardinal(Cap - 1) then Exit(string(PWideChar(Buf)));
    Cap := Cap * 2;
  end;
  Result := string(PWideChar(Buf));
end;

// 空串转 nil，避免 C++ 侧误判
function PwdOrNil(const APassword: string): PWideChar;
begin
  if APassword = '' then
    Result := nil
  else
    Result := PWideChar(APassword);
end;

{ TPdfium }

constructor TPdfium.Create(const ADllName: string);
begin
  inherited Create;
  FDocuments := TList<TPdfDocument>.Create;

  FLibHandle := LoadLibrary(PWideChar(ADllName));
  if FLibHandle = 0 then raise EPdfiumError.CreateFmt('无法加载 %s（系统错误码 %d）', [ADllName, GetLastError]);

  FCreateProc := GetProcAddress(FLibHandle, 'PdfiumCreate');
  if not Assigned(FCreateProc) then
  begin
    FreeLibrary(FLibHandle);
    FLibHandle := 0;
    raise EPdfiumError.CreateFmt('%s 中找不到导出函数 PdfiumCreate', [ADllName]);
  end;

  FIntf := FCreateProc(PDFIUM_SDK_VERSION);
  if FIntf = nil then
  begin
    FreeLibrary(FLibHandle);
    FLibHandle := 0;
    raise EPdfiumError.Create('PdfiumCreate 失败：头文件与 DLL 接口版本不匹配');
  end;

  FVtbl := PPdfiumVtbl(Pointer(FIntf)^);
end;

destructor TPdfium.Destroy;
var
  i: Integer;
begin
  // 先释放所有仍存活的文档，避免 DLL 卸载后回调野指针
  for i := FDocuments.Count - 1 downto 0 do FDocuments[i].Free;
  FDocuments.Clear;
  FDocuments.Free;

  if FIntf <> nil then
  begin
    FVtbl.Destroy(FIntf);
    FIntf := nil;
  end;

  if FLibHandle <> 0 then
  begin
    FreeLibrary(FLibHandle);
    FLibHandle := 0;
  end;
  inherited;
end;

function TPdfium.GetBuildInfo: string;
var
  Buf : array [0 .. 255] of AnsiChar;
  Need: Integer;
begin
  Buf[0] := #0;
  Need   := FVtbl.GetBuildInfo(FIntf, @Buf[0], SizeOf(Buf));
  if Need <= 0 then
    Result := ''
  else
    Result := string(AnsiString(PAnsiChar(@Buf[0])));
end;

function TPdfium.GetLastError: Integer;
begin
  Result := FVtbl.GetLastError(FIntf);
end;

function TPdfium.GetSdkVersion: Integer;
begin
  Result := FVtbl.GetSdkVersion(FIntf);
end;

function TPdfium.LoadDocument(const AFileName: string; const APassword: string): TPdfDocument;
var
  DocIntf: Pointer;
begin
  Result := nil;
  if AFileName = '' then Exit;
  DocIntf := FVtbl.LoadDocument(FIntf, PWideChar(AFileName), PwdOrNil(APassword));
  if DocIntf = nil then Exit;
  
  Result := TPdfDocument.Create(Self, DocIntf);
  FDocuments.Add(Result);
end;

function TPdfium.LoadDocumentFromStream(AStream: TStream; const APassword: string): TPdfDocument;
var
  Data  : TBytes;
  OldPos: Int64;
  Remain: Int64;
begin
  Result := nil;
  if AStream = nil then Exit;
  
  OldPos           := AStream.Position;
  AStream.Position := 0;
  Remain           := AStream.Size;
  if Remain <= 0 then Exit;
  
  SetLength(Data, Integer(Remain));
  AStream.ReadBuffer(Data[0], Integer(Remain));
  AStream.Position := OldPos;
  Result           := LoadDocumentFromMemory(@Data[0], Length(Data), APassword);
end;

function TPdfium.LoadDocumentFromMemory(AData: Pointer; ASize: Integer; const APassword: string): TPdfDocument;
var
  DocIntf: Pointer;
begin
  Result := nil;
  if (AData = nil) or (ASize <= 0) then Exit;
  
  DocIntf := FVtbl.LoadDocumentFromMemory(FIntf, AData, ASize, PwdOrNil(APassword));
  if DocIntf = nil then Exit;
  
  Result := TPdfDocument.Create(Self, DocIntf);
  FDocuments.Add(Result);
end;

class function TPdfium.ErrorText(AError: Integer): string;
begin
  case AError of
    PDFERR_SUCCESS:
      Result := '成功';
    PDFERR_UNKNOWN:
      Result := '未知错误';
    PDFERR_FILE:
      Result := '文件不存在或无法打开';
    PDFERR_FORMAT:
      Result := '不是有效的 PDF 或文件已损坏';
    PDFERR_PASSWORD:
      Result := '需要密码或密码错误';
    PDFERR_SECURITY:
      Result := '文档安全策略不支持';
    PDFERR_PAGE:
      Result := '页码越界或页面加载失败';
    PDFERR_INVALID_ARGUMENT:
      Result := '参数无效';
    PDFERR_NOT_SUPPORTED:
      Result := '不支持的操作';
    PDFERR_OUT_OF_MEMORY:
      Result := '内存不足';
  else
    Result := Format('未知错误码 %d', [AError]);
  end;
end;

{ TPdfDocument }

constructor TPdfDocument.Create(AOwner: TPdfium; AIntf: Pointer);
begin
  inherited Create;
  FOwner := AOwner;
  FIntf  := AIntf;
  FVtbl  := PPdfDocumentVtbl(Pointer(AIntf)^);
  FPages := TList<TPdfPage>.Create;
end;

destructor TPdfDocument.Destroy;
var
  i: Integer;
begin
  // 先让所有页面对象失效，防止用户继续使用已释放的句柄
  for i := 0 to FPages.Count - 1 do FPages[i].FIntf := nil;
  FPages.Clear;
  FPages.Free;

  if FIntf <> nil then
  begin
    FVtbl.Destroy(FIntf);
    FIntf := nil;
  end;

  if FOwner <> nil then FOwner.FDocuments.Remove(Self);
  inherited;
end;

procedure TPdfDocument.UnregisterPage(APage: TPdfPage);
begin
  FPages.Remove(APage);
end;

function TPdfDocument.PageCount: Integer;
begin
  if FIntf = nil then Exit(0);
  Result := FVtbl.GetPageCount(FIntf);
end;

function TPdfDocument.PageSize(AIndex: Integer; out ASize: TPdfSizeF): Boolean;
begin
  ASize.Width  := 0;
  ASize.Height := 0;
  Result       := (FIntf <> nil) and (FVtbl.GetPageSize(FIntf, AIndex, @ASize) <> 0);
end;

function TPdfDocument.LoadPage(AIndex: Integer): TPdfPage;
var
  PageIntf: Pointer;
  Size    : TPdfSizeF;
begin
  Result := nil;
  if FIntf = nil then Exit;
  if (AIndex < 0) or (AIndex >= PageCount) then Exit;

  PageIntf := FVtbl.LoadPage(FIntf, AIndex);
  if PageIntf = nil then Exit;

  Result := TPdfPage.Create(Self, PageIntf, AIndex);
  if PageSize(AIndex, Size) then
  begin
    Result.FWidth  := Size.Width;
    Result.FHeight := Size.Height;
  end;
  FPages.Add(Result);
end;

function TPdfDocument.MetaText(const ATag: string): string;
var
  Tag: AnsiString;
begin
  if FIntf = nil then Exit('');
  Tag    := AnsiString(ATag);
  Result := ReadWideString(
    function(ABuf: PWideChar; ABufLen: Integer): Integer
    begin
      Result := FVtbl.GetMetaText(FIntf, PAnsiChar(Tag), ABuf, ABufLen);
    end);
end;

function TPdfDocument.Title: string;
begin
  Result := MetaText('Title');
end;

function TPdfDocument.Author: string;
begin
  Result := MetaText('Author');
end;

function TPdfDocument.Subject: string;
begin
  Result := MetaText('Subject');
end;

function TPdfDocument.Keywords: string;
begin
  Result := MetaText('Keywords');
end;

function TPdfDocument.Creator: string;
begin
  Result := MetaText('Creator');
end;

function TPdfDocument.Producer: string;
begin
  Result := MetaText('Producer');
end;

function TPdfDocument.IsEncrypted: Boolean;
begin
  Result := (FIntf <> nil) and (FVtbl.IsEncrypted(FIntf) <> 0);
end;

function TPdfDocument.FileVersion: Integer;
begin
  if FIntf = nil then Exit(0);
  Result := FVtbl.GetFileVersion(FIntf);
end;

function TPdfDocument.PageMode: Integer;
begin
  if FIntf = nil then Exit(PPM_UNKNOWN);
  Result := FVtbl.GetPageMode(FIntf);
end;

function TPdfDocument.Permissions: Cardinal;
begin
  if FIntf = nil then Exit(0);
  Result := FVtbl.GetPermissions(FIntf);
end;

function TPdfDocument.ReadBookmarkTitle(AIndex: Integer; out AInfo: TPdfBookmarkInfo): string;
var
  Info: TPdfBookmarkInfo;
begin
  Info.PageIndex := -1;
  Info.Level     := 0;
  Result         := ReadWideString(
    function(ABuf: PWideChar; ABufLen: Integer): Integer
    begin
      Result := FVtbl.GetBookmark(FIntf, AIndex, @Info, ABuf, ABufLen);
      if Result <> 0 then Result := StrLen(ABuf) + 1;
    end);
  AInfo := Info;
end;

function TPdfDocument.Bookmarks: TPdfBookmarks;
var
  i, Count: Integer;
  Info    : TPdfBookmarkInfo;
begin
  SetLength(Result, 0);
  if FIntf = nil then Exit;

  Count := FVtbl.GetBookmarkCount(FIntf);
  if Count <= 0 then Exit;

  SetLength(Result, Count);
  for i := 0 to Count - 1 do
  begin
    Result[i].Title     := ReadBookmarkTitle(i, Info);
    Result[i].PageIndex := Info.PageIndex;
    Result[i].Level     := Info.Level;
  end;
end;

function TPdfDocument.FindText(const AText: string; out APage, ACharIndex, ACharCount: Integer; AStartPage, AFlags: Integer): Integer;
begin
  APage      := -1;
  ACharIndex := -1;
  ACharCount := 0;
  if (FIntf = nil) or (AText = '') then Exit(-1);
  Result := FVtbl.FindTextInAllPages(FIntf, PWideChar(AText), AStartPage, AFlags, @APage, @ACharIndex, @ACharCount);
end;

function TPdfDocument.SaveToFile(const AFileName: string): Boolean;
begin
  Result := (FIntf <> nil) and (AFileName <> '') and (FVtbl.SaveToFile(FIntf, PWideChar(AFileName)) <> 0);
end;

function TPdfDocument.SaveToBuffer: TBytes;
var
  Size: Integer;
begin
  SetLength(Result, 0);
  if FIntf = nil then Exit;
  
  Size := FVtbl.SaveToBuffer(FIntf, nil, 0);
  if Size <= 0 then Exit;
  
  SetLength(Result, Size);
  Size := FVtbl.SaveToBuffer(FIntf, @Result[0], Size);
  if Size <= 0 then
    SetLength(Result, 0)
  else
    SetLength(Result, Size);
end;

function TPdfDocument.HasForm: Boolean;
begin
  Result := (FIntf <> nil) and (FVtbl.HasForm(FIntf) <> 0);
end;

function TPdfDocument.FormFields: TPdfFormFields;
var
  i, Count: Integer;
  Info    : TPdfFormFieldInfo;
begin
  SetLength(Result, 0);
  if FIntf = nil then Exit;

  Count := FVtbl.GetFormFieldCount(FIntf);
  if Count <= 0 then Exit;

  SetLength(Result, Count);
  for i := 0 to Count - 1 do
  begin
    Info.FieldType   := PFFT_UNKNOWN;
    Info.Flags       := 0;
    Info.PageIndex   := -1;
    Info.Reserved    := 0;
    Info.Rect.Left   := 0;
    Info.Rect.Top    := 0;
    Info.Rect.Right  := 0;
    Info.Rect.Bottom := 0;

    Result[i].Name := ReadWideString(
      function(ABuf: PWideChar; ABufLen: Integer): Integer
      begin
        Result := FVtbl.GetFormField(FIntf, i, @Info, ABuf, ABufLen, nil, 0);
        if Result <> 0 then Result := StrLen(ABuf) + 1;
      end);

    Result[i].Value := ReadWideString(
      function(ABuf: PWideChar; ABufLen: Integer): Integer
      begin
        Result := FVtbl.GetFormField(FIntf, i, nil, nil, 0, ABuf, ABufLen);
        if Result <> 0 then Result := StrLen(ABuf) + 1;
      end);

    Result[i].FieldType := Info.FieldType;
    Result[i].PageIndex := Info.PageIndex;
    Result[i].Rect      := Info.Rect;
  end;
end;

function TPdfDocument.SetFormFieldValue(const AName, AValue: string): Boolean;
begin
  Result := (FIntf <> nil) and (FVtbl.SetFormFieldValue(FIntf, PWideChar(AName), PWideChar(AValue)) <> 0);
end;

function TPdfDocument.SetFormFieldChecked(const AName: string; AChecked: Boolean): Boolean;
begin
  Result := (FIntf <> nil) and (FVtbl.SetFormFieldChecked(FIntf, PWideChar(AName), Ord(AChecked)) <> 0);
end;

{ TPdfPage }

constructor TPdfPage.Create(ADocument: TPdfDocument; AIntf: Pointer; AIndex: Integer);
begin
  inherited Create;
  FDocument  := ADocument;
  FIntf      := AIntf;
  FVtbl      := PPdfPageVtbl(Pointer(AIntf)^);
  FIndex     := AIndex;
  FTextPages := TList<TPdfTextPage>.Create;
  FWidth     := FVtbl.GetWidth(FIntf);
  FHeight    := FVtbl.GetHeight(FIntf);
end;

destructor TPdfPage.Destroy;
var
  i: Integer;
begin
  for i := FTextPages.Count - 1 downto 0 do FTextPages[i].Free;
  FTextPages.Clear;
  FTextPages.Free;

  if FIntf <> nil then
  begin
    FVtbl.Destroy(FIntf);
    FIntf := nil;
  end;

  if FDocument <> nil then FDocument.UnregisterPage(Self);
  inherited;
end;

procedure TPdfPage.UnregisterTextPage(ATextPage: TPdfTextPage);
begin
  FTextPages.Remove(ATextPage);
end;

function TPdfPage.RenderToBuffer(ABuffer: Pointer; AWidth, AHeight, AStride: Integer; ARotate: Integer; AFlags: Integer; AWithForm: Boolean): Boolean;
begin
  Result := False;
  if (FIntf = nil) or (ABuffer = nil) or (AWidth <= 0) or (AHeight <= 0) then Exit;

  if AStride <= 0 then AStride := AWidth * 4;

  if AWithForm then
    Result := FVtbl.RenderWithForm(FIntf, ABuffer, AWidth, AHeight, AStride, PBF_BGRA, ARotate, AFlags) <> 0
  else
    Result := FVtbl.Render(FIntf, ABuffer, AWidth, AHeight, AStride, PBF_BGRA, ARotate, AFlags) <> 0;
end;

function TPdfPage.RenderToBitmap(ABitmap: TBitmap; ADPI, ARotate, AFlags: Integer; AWithForm: Boolean): Boolean;
var
  W, H, Stride, y: Integer;
  Buffer         : array of Byte;
begin
  Result := False;
  if (ABitmap = nil) or (FIntf = nil) or (ADPI <= 0) then Exit;

  W := Round(FWidth * ADPI / 72);
  H := Round(FHeight * ADPI / 72);
  if (W <= 0) or (H <= 0) then Exit;

  Stride := W * 4;
  SetLength(Buffer, Stride * H);

  Result := RenderToBuffer(@Buffer[0], W, H, Stride, ARotate, AFlags, AWithForm);
  if not Result then Exit;

  ABitmap.PixelFormat := pf32bit;
  ABitmap.SetSize(W, H);
  // PDFium 输出为自上而下，TBitmap.ScanLine[0] 亦为顶行，逐行拷贝即可
  for y := 0 to H - 1 do Move(Buffer[y * Stride], ABitmap.ScanLine[y]^, Stride);
end;

function TPdfPage.CreateTextPage: TPdfTextPage;
var
  TextIntf: Pointer;
begin
  Result := nil;
  if FIntf = nil then Exit;
  TextIntf := FVtbl.CreateTextPage(FIntf);
  if TextIntf = nil then Exit;
  
  Result := TPdfTextPage.Create(Self, TextIntf);
  FTextPages.Add(Result);
end;

function TPdfPage.Text: string;
var
  TextPage: TPdfTextPage;
begin
  Result   := '';
  TextPage := CreateTextPage;
  if TextPage = nil then Exit;
  try
    Result := TextPage.GetText(0, TextPage.CharCount);
  finally
    TextPage.Free;
  end;
end;

function TPdfPage.Links: TPdfLinks;
var
  i, Count  : Integer;
  L, T, R, B: Single;
begin
  SetLength(Result, 0);
  if FIntf = nil then Exit;
  Count := FVtbl.GetLinkCount(FIntf);
  if Count <= 0 then Exit;

  SetLength(Result, Count);
  for i := 0 to Count - 1 do
  begin
    L := 0;
    T := 0;
    R := 0;
    B := 0;
    if FVtbl.GetLink(FIntf, i, @L, @T, @R, @B, nil, 0) = 0 then Continue;
    Result[i].Rect.Left   := L;
    Result[i].Rect.Top    := T;
    Result[i].Rect.Right  := R;
    Result[i].Rect.Bottom := B;
    Result[i].DestPage    := -1;
    Result[i].Url         := ReadWideString(
      function(ABuf: PWideChar; ABufLen: Integer): Integer
      begin
        Result := FVtbl.GetLink(FIntf, i, nil, nil, nil, nil, ABuf, ABufLen);
        if Result <> 0 then Result := StrLen(ABuf) + 1;
      end);
  end;
end;

function TPdfPage.AnnotCount: Integer;
begin
  if FIntf = nil then Exit(0);
  Result := FVtbl.GetAnnotCount(FIntf);
end;

function TPdfPage.AnnotType(AIndex: Integer): string;
begin
  Result := '';
  if FIntf = nil then Exit;
  
  Result := ReadWideString(
    function(ABuf: PWideChar; ABufLen: Integer): Integer
    begin
      Result := FVtbl.GetAnnotType(FIntf, AIndex, ABuf, ABufLen);
      if Result <> 0 then Result := StrLen(ABuf) + 1;
    end);
end;

function TPdfPage.BoundingBox: TPdfRectF;
var
  L, T, R, B: Single;
begin
  Result.Left   := 0;
  Result.Top    := 0;
  Result.Right  := FWidth;
  Result.Bottom := FHeight;
  if FIntf = nil then
    Exit;
  L := 0;
  T := 0;
  R := 0;
  B := 0;
  if FVtbl.GetBoundingBox(FIntf, @L, @T, @R, @B) <> 0 then
  begin
    Result.Left   := L;
    Result.Top    := T;
    Result.Right  := R;
    Result.Bottom := B;
  end;
end;

function TPdfPage.GetRotation: Integer;
begin
  if FIntf = nil then Exit(0);
  Result := FVtbl.GetRotation(FIntf);
end;

procedure TPdfPage.SetRotation(AValue: Integer);
begin
  if FIntf = nil then Exit;
  FVtbl.SetRotation(FIntf, AValue);
  FWidth  := FVtbl.GetWidth(FIntf);
  FHeight := FVtbl.GetHeight(FIntf);
end;

function TPdfPage.PageToDevice(APageX, APageY: Single; AWidth, AHeight, ARotate: Integer; out ADevX, ADevY: Integer): Boolean;
begin
  ADevX  := 0;
  ADevY  := 0;
  Result := (FIntf <> nil) and (FVtbl.PageToDevice(FIntf, APageX, APageY, @ADevX, @ADevY, 0, 0, AWidth, AHeight, ARotate) <> 0);
end;

function TPdfPage.DeviceToPage(ADevX, ADevY: Integer; AWidth, AHeight, ARotate: Integer; out APageX, APageY: Single): Boolean;
begin
  APageX := 0;
  APageY := 0;
  Result := (FIntf <> nil) and (FVtbl.DeviceToPage(FIntf, ADevX, ADevY, @APageX, @APageY, 0, 0, AWidth, AHeight, ARotate) <> 0);
end;

{ TPdfTextPage }

constructor TPdfTextPage.Create(AOwner: TPdfPage; AIntf: Pointer);
begin
  inherited Create;
  FOwner := AOwner;
  FIntf  := AIntf;
  FVtbl  := PPdfTextPageVtbl(Pointer(AIntf)^);
end;

destructor TPdfTextPage.Destroy;
begin
  if FIntf <> nil then
  begin
    FVtbl.Destroy(FIntf);
    FIntf := nil;
  end;
  if FOwner <> nil then FOwner.UnregisterTextPage(Self);
  inherited;
end;

function TPdfTextPage.GetCharCount: Integer;
begin
  if FIntf = nil then Exit(0);
  Result := FVtbl.GetCharCount(FIntf);
end;

function TPdfTextPage.GetText(AStart, ACount: Integer): string;
var
  Need, Got: Integer;
  Buf      : array of WideChar;
begin
  Result := '';
  if FIntf = nil then Exit;

  Need := FVtbl.GetText(FIntf, AStart, ACount, nil, 0);
  if Need <= 1 then Exit;

  SetLength(Buf, Need + 2);
  Buf[0] := #0;
  Got    := FVtbl.GetText(FIntf, AStart, ACount, PWideChar(Buf), Length(Buf));
  if Got <= 0 then Exit;
  
  Result := string(PWideChar(Buf));
end;

function TPdfTextPage.GetBoundedText(const ARect: TPdfRectF): string;
begin
  Result := ReadWideString(
    function(ABuf: PWideChar; ABufLen: Integer): Integer
    begin
      Result := FVtbl.GetBoundedText(FIntf, ARect.Left, ARect.Top, ARect.Right, ARect.Bottom, ABuf, ABufLen);
      if Result > 0 then Result := Result + 1;
    end);
end;

function TPdfTextPage.CharBox(AIndex: Integer; out ARect: TPdfRectF): Boolean;
var
  L, T, R, B: Single;
begin
  ARect.Left   := 0;
  ARect.Top    := 0;
  ARect.Right  := 0;
  ARect.Bottom := 0;
  if FIntf = nil then Exit(False);
  
  L      := 0;
  T      := 0;
  R      := 0;
  B      := 0;
  Result := FVtbl.GetCharBox(FIntf, AIndex, @L, @T, @R, @B) <> 0;
  if Result then
  begin
    ARect.Left   := L;
    ARect.Top    := T;
    ARect.Right  := R;
    ARect.Bottom := B;
  end;
end;

function TPdfTextPage.CharIndexAtPos(AX, AY, ATolX, ATolY: Single): Integer;
begin
  if FIntf = nil then Exit(-1);
  Result := FVtbl.GetCharIndexAtPos(FIntf, AX, AY, ATolX, ATolY);
end;

function TPdfTextPage.Search(const AText: string; AStartIndex, AFlags: Integer; out AFoundIndex, AFoundCount: Integer): Boolean;
begin
  AFoundIndex := -1;
  AFoundCount := 0;
  if (FIntf = nil) or (AText = '') then Exit(False);
  Result := FVtbl.SearchText(FIntf, PWideChar(AText), AStartIndex, AFlags, @AFoundIndex, @AFoundCount) <> 0;
end;

function TPdfTextPage.HighlightRects(AStart, ACount: Integer): TArray<TPdfRectF>;
var
  L, T, R, B: Single;
begin
  SetLength(Result, 0);
  if FIntf = nil then Exit;
  var Count := FVtbl.GetTextRectCount(FIntf, AStart, ACount);
  if Count <= 0 then Exit;

  SetLength(Result, Count);
  for var i := 0 to Count - 1 do
  begin
    L := 0;
    T := 0;
    R := 0;
    B := 0;
    FVtbl.GetTextRect(FIntf, i, @L, @T, @R, @B);
    Result[i].Left   := L;
    Result[i].Top    := T;
    Result[i].Right  := R;
    Result[i].Bottom := B;
  end;
end;

end.
