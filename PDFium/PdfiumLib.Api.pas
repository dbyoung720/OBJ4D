unit PdfiumLib.Api;

interface

uses PdfiumLib.Types;

type
  PPdfiumVtbl      = ^TPdfiumVtbl;
  PPdfDocumentVtbl = ^TPdfDocumentVtbl;
  PPdfPageVtbl     = ^TPdfPageVtbl;
  PPdfTextPageVtbl = ^TPdfTextPageVtbl;

  // 库实例接口（对应 C++ IPdfium）
  TPdfiumVtbl = record
    GetSdkVersion: function(AInst: Pointer): Integer; stdcall;
    GetBuildInfo: function(AInst: Pointer; ABuf: PAnsiChar; ABufLen: Integer): Integer; stdcall;
    GetLastError: function(AInst: Pointer): Integer; stdcall;
    LoadDocument: function(AInst: Pointer; APath: PWideChar; APassword: PWideChar): Pointer; stdcall;
    LoadDocumentFromMemory: function(AInst: Pointer; AData: Pointer; ASize: Integer; APassword: PWideChar): Pointer; stdcall;
    LoadDocumentFromCallback: function(AInst: Pointer; AReadProc: TPdfReadBlockProc; AUser: Pointer; ASize: Int64; APassword: PWideChar): Pointer; stdcall;
    SetLogCallback: procedure(AInst: Pointer; AProc: TPdfLogProc; AUser: Pointer); stdcall;
    Destroy: procedure(AInst: Pointer); stdcall;
  end;

  // 文档接口（对应 C++ IPdfDocument）
  TPdfDocumentVtbl = record
    GetPageCount: function(AInst: Pointer): Integer; stdcall;
    LoadPage: function(AInst: Pointer; AIndex: Integer): Pointer; stdcall;
    GetPageSize: function(AInst: Pointer; AIndex: Integer; ASize: PPdfSizeF): Integer; stdcall;
    GetPermissions: function(AInst: Pointer): Cardinal; stdcall;
    IsEncrypted: function(AInst: Pointer): Integer; stdcall;
    GetFileVersion: function(AInst: Pointer): Integer; stdcall;
    GetMetaText: function(AInst: Pointer; ATag: PAnsiChar; ABuf: PWideChar; ABufLen: Integer): Integer; stdcall;
    GetPageMode: function(AInst: Pointer): Integer; stdcall;
    GetBookmarkCount: function(AInst: Pointer): Integer; stdcall;
    GetBookmark: function(AInst: Pointer; AIndex: Integer; AInfo: PPdfBookmarkInfo; ATitle: PWideChar; ATitleLen: Integer): Integer; stdcall;
    SaveToFile: function(AInst: Pointer; APath: PWideChar): Integer; stdcall;
    SaveToBuffer: function(AInst: Pointer; ABuffer: Pointer; ABufSize: Integer): Integer; stdcall;
    HasForm: function(AInst: Pointer): Integer; stdcall;
    GetFormFieldCount: function(AInst: Pointer): Integer; stdcall;
    GetFormField: function(AInst: Pointer; AIndex: Integer; AInfo: PPdfFormFieldInfo; AName: PWideChar; ANameLen: Integer; AValue: PWideChar; AValueLen: Integer): Integer; stdcall;
    SetFormFieldValue: function(AInst: Pointer; AName: PWideChar; AValue: PWideChar): Integer; stdcall;
    SetFormFieldChecked: function(AInst: Pointer; AName: PWideChar; AChecked: Integer): Integer; stdcall;
    FindTextInAllPages: function(AInst: Pointer; AText: PWideChar; AStartPage: Integer; AFlags: Integer; APageIndex: PInteger; ACharIndex: PInteger; ACharCount: PInteger): Integer; stdcall;
    Destroy: procedure(AInst: Pointer); stdcall;
  end;

  // 页面接口（对应 C++ IPdfPage）
  TPdfPageVtbl = record
    GetWidth: function(AInst: Pointer): Single; stdcall;
    GetHeight: function(AInst: Pointer): Single; stdcall;
    GetRotation: function(AInst: Pointer): Integer; stdcall;
    SetRotation: procedure(AInst: Pointer; ARotation: Integer); stdcall;
    Render: function(AInst: Pointer; ABuffer: Pointer; AWidth, AHeight, AStride, AFormat, ARotate, AFlags: Integer): Integer; stdcall;
    RenderWithForm: function(AInst: Pointer; ABuffer: Pointer; AWidth, AHeight, AStride, AFormat, ARotate, AFlags: Integer): Integer; stdcall;
    CreateTextPage: function(AInst: Pointer): Pointer; stdcall;
    GetLinkCount: function(AInst: Pointer): Integer; stdcall;
    GetLink: function(AInst: Pointer; AIndex: Integer; ALeft, ATop, ARight, ABottom: PSingle; AUrl: PWideChar; AUrlLen: Integer): Integer; stdcall;
    PageToDevice: function(AInst: Pointer; APageX, APageY: Single; ADevX, ADevY: PInteger; AStartX, AStartY, ASizeX, ASizeY, ARotate: Integer): Integer; stdcall;
    DeviceToPage: function(AInst: Pointer; ADevX, ADevY: Integer; APageX, APageY: PSingle; AStartX, AStartY, ASizeX, ASizeY, ARotate: Integer): Integer; stdcall;
    GetAnnotCount: function(AInst: Pointer): Integer; stdcall;
    GetAnnotType: function(AInst: Pointer; AIndex: Integer; ABuf: PWideChar; ABufLen: Integer): Integer; stdcall;
    GetBoundingBox: function(AInst: Pointer; ALeft, ATop, ARight, ABottom: PSingle): Integer; stdcall;
    Destroy: procedure(AInst: Pointer); stdcall;
  end;

  // 文本页接口（对应 C++ IPdfTextPage）
  TPdfTextPageVtbl = record
    GetCharCount: function(AInst: Pointer): Integer; stdcall;
    GetText: function(AInst: Pointer; AStart, ACount: Integer; ABuf: PWideChar; ABufLen: Integer): Integer; stdcall;
    GetBoundedText: function(AInst: Pointer; ALeft, ATop, ARight, ABottom: Single; ABuf: PWideChar; ABufLen: Integer): Integer; stdcall;
    GetCharBox: function(AInst: Pointer; AIndex: Integer; ALeft, ATop, ARight, ABottom: PSingle): Integer; stdcall;
    GetCharIndexAtPos: function(AInst: Pointer; AX, AY, ATolX, ATolY: Single): Integer; stdcall;
    GetTextRectCount: function(AInst: Pointer; AStart, ACount: Integer): Integer; stdcall;
    GetTextRect: function(AInst: Pointer; AIndex: Integer; ALeft, ATop, ARight, ABottom: PSingle): Integer; stdcall;
    SearchText: function(AInst: Pointer; AText: PWideChar; AStartIndex, AFlags: Integer; AFoundIndex, AFoundCount: PInteger): Integer; stdcall;
    Destroy: procedure(AInst: Pointer); stdcall;
  end;

implementation

end.
