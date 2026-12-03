unit V8;
{ *******************************************************************************
  V8 引擎 Delphi 单元（Delphi 13.2 / Win32 + Win64）

  用法：
  var V8 := TV8Engine.Create;
  try
    V8.Exec('var a = 1 + 2;');
    ShowMessage(V8.EvalStr('"结果:" + a'));
  finally
    V8.Free;
  end;
  ******************************************************************************* }

interface

uses Windows, SysUtils, Classes;

const
  V8DLL = 'v8.dll';

  V8DLL_S_OK          = HResult($00000000);
  V8DLL_E_FAIL        = HResult($80004005);
  V8DLL_E_INVALIDARG  = HResult($80070057);
  V8DLL_E_OUTOFMEMORY = HResult($8007000E);
  V8DLL_E_POINTER     = HResult($80004003);
  V8DLL_E_NOINTERFACE = HResult($80004002);
  V8DLL_E_SCRIPT      = HResult($80040200);

type
  { 值类型 }
  TV8Kind = (vkUndefined, vkNull, vkBoolean, vkNumber, vkString, vkObject, vkFunction, vkArray, vkBigInt, vkSymbol);

  IV8Context = interface;

  { 宿主函数回调：Argv 中字符串为原文，其余为 JSON 文本；
    ResultJson 必须用 V8DLL_AllocString 分配（或返回 nil 表示 undefined）；
    返回 0 表示成功，非 0 表示抛异常且 ResultJson 作为异常消息。 }
  TV8HostFunction = function(UserData: Pointer; Argc: Integer; Argv: PPWideChar; out ResultJson: PWideChar): Integer; stdcall;

  { 运行时，对应一个 v8::Isolate }
  IV8Runtime = interface(IUnknown)
    ['{7F3C1A20-4D5E-4B8A-9C11-6A2E5F0D8B31}']
    function CreateContext(out Ctx: IV8Context): HResult; stdcall;
    function SetFlags(const Flags: PWideChar): HResult; stdcall;
    function GetVersionString(out Version: PWideChar): HResult; stdcall;
    procedure CollectGarbage; stdcall;
    procedure LowMemoryNotification; stdcall;
    procedure TerminateExecution; stdcall;
  end;

  { 上下文，对应一个 v8::Context }
  IV8Context = interface(IUnknown)
    ['{9B2D4E60-1C7A-4F35-A8D2-3E5B7C9F1A48}']
    function Execute(const Code, Name: PWideChar): HResult; stdcall;
    function Evaluate(const Code, Name: PWideChar; out Kind: Integer; out Json: PWideChar): HResult; stdcall;
    function EvaluateString(const Code, Name: PWideChar; out Value: PWideChar): HResult; stdcall;
    function EvaluateNumber(const Code, Name: PWideChar; out Value: Double): HResult; stdcall;
    function EvaluateBoolean(const Code, Name: PWideChar; out Value: LongBool): HResult; stdcall;
    function SetGlobal(const Name, Json: PWideChar): HResult; stdcall;
    function GetGlobal(const Name: PWideChar; out Kind: Integer; out Json: PWideChar): HResult; stdcall;
    function RegisterFunction(const Name: PWideChar; Fn: TV8HostFunction; UserData: Pointer): HResult; stdcall;
    function CallFunction(const Name, ArgsJson: PWideChar; out Kind: Integer; out Json: PWideChar): HResult; stdcall;
    function GetLastErrorMessage(out Message: PWideChar): HResult; stdcall;
    procedure ClearLastError; stdcall;
  end;

  { 运行时创建参数 }
  TV8CreateParams = record
    structSize: LongWord;
    maxHeapBytes: UInt64;
    Flags: PWideChar;
    threadPoolSize: Integer;
  end;

{ ---- 导出 C 函数 ---- }
procedure V8DLL_Initialize; stdcall; external V8DLL;
procedure V8DLL_Shutdown; stdcall; external V8DLL;
function V8DLL_CreateRuntime(out RT: IV8Runtime): HResult; stdcall; external V8DLL;
function V8DLL_CreateRuntimeEx(const Params: TV8CreateParams; out RT: IV8Runtime): HResult; stdcall; external V8DLL;
procedure V8DLL_DestroyRuntime(RT: Pointer); stdcall; external V8DLL;
function V8DLL_CreateContext(RT: IV8Runtime; out Ctx: IV8Context): HResult; stdcall; external V8DLL;
procedure V8DLL_DestroyContext(Ctx: Pointer); stdcall; external V8DLL;
function V8DLL_GetVersionString(out Version: PWideChar): HResult; stdcall; external V8DLL;
procedure V8DLL_FreeString(S: PWideChar); stdcall; external V8DLL;
function V8DLL_AllocString(const S: PWideChar): PWideChar; stdcall; external V8DLL;

type
  { 宿主函数事件：Args 为已转成文本的参数，返回 JSON 文本作为 JS 返回值 }
  TV8HostFuncEvent = function(const Args: array of string): string of object;

  TV8HostEntry = class
  public
    Name: string;
    Func: TV8HostFuncEvent;
  end;

  { 便捷封装：运行时 + 上下文 + 宿主函数注册 + 错误信息 }
  TV8Engine = class
  private
    FRuntime: IV8Runtime;
    FContext: IV8Context;
    FHosts  : TList;
    FVersion: string;
    procedure Check(aResult: HResult; const aWhat: string);
  public
    constructor Create(aMaxHeapMB: UInt64 = 0; const aFlags: string = '');
    destructor Destroy; override;

    { 执行脚本，忽略返回值；失败返回 False，错误见 LastError }
    function Exec(const aCode: string; const aName: string = 'script.js'): Boolean;

    { 求值并取字符串结果 }
    function EvalStr(const aCode: string; const aName: string = 'eval.js'): string;

    { 求值并取数字结果 }
    function EvalNum(const aCode: string; const aName: string = 'eval.js'): Double;

    { 求值并取布尔结果 }
    function EvalBool(const aCode: string; const aName: string = 'eval.js'): Boolean;

    { 求值并取 JSON 文本结果，同时带回类型 }
    function EvalJson(const aCode: string; out aKind: TV8Kind; const aName: string = 'eval.js'): string; overload;
    function EvalJson(const aCode: string; const aName: string = 'eval.js'): string; overload;

    { 以 JSON 文本读写全局变量 }
    procedure SetGlobal(const aName, aJson: string);
    function GetGlobal(const aName: string): string;

    { 调用全局函数，参数用 JSON 数组表示 }
    function Call(const aFuncName: string; const aArgsJson: string = ''): string;

    { 向 JS 注册宿主函数（内部回调到 Delphi 事件） }
    procedure RegisterFunction(const aName: string; aFunc: TV8HostFuncEvent);

    { 最近一次脚本错误的完整描述（含 JS 堆栈） }
    function LastError: string;
    procedure ClearLastError;

    procedure CollectGarbage;

    property Runtime: IV8Runtime read FRuntime;
    property Context: IV8Context read FContext;
    property Version: string read FVersion;
  end;

{ 取 V8 版本号 }
function V8Version: string;

implementation

type
  { C 侧传入的是 wchar_t* 数组（即 PWideChar 的数组），Delphi 里指针类型不能直接下标访问，这里用一个等价的数组类型做转换。 }
  TArgvArray = array [0 .. (MaxInt div SizeOf(PWideChar)) - 1] of PWideChar;
  PArgvArray = ^TArgvArray;

  { ---------------------------------------------------------------------------
    宿主回调：把 JS 调用转发到 Delphi 事件
    --------------------------------------------------------------------------- }
function V8HostCallback(UserData: Pointer; Argc: Integer; Argv: PPWideChar; out ResultJson: PWideChar): Integer; stdcall;
var
  Entry: TV8HostEntry;
  Args : array of string;
  I    : Integer;
  R    : string;
begin
  ResultJson := nil;
  Entry      := TV8HostEntry(UserData);
  if (Entry = nil) or not Assigned(Entry.Func) then
  begin
    ResultJson := V8DLL_AllocString('宿主函数未绑定');
    Result     := 1;
    Exit;
  end;

  SetLength(Args, Argc);
  for I := 0 to Argc - 1 do
  begin
    if PArgvArray(Argv)^[I] = nil then
      Args[I] := 'null'
    else
      Args[I] := string(PArgvArray(Argv)^[I]);
  end;

  try
    R := Entry.Func(Args);
    if R = '' then
      ResultJson := nil
    else
      ResultJson := V8DLL_AllocString(PWideChar(R));
    Result       := 0;
  except
    on E: Exception do
    begin
      ResultJson := V8DLL_AllocString(PWideChar(E.Message));
      Result     := 1;
    end;
  end;
end;

{ ---------------------------------------------------------------------------
  TV8Engine
  --------------------------------------------------------------------------- }
constructor TV8Engine.Create(aMaxHeapMB: UInt64; const aFlags: string);
var
  Params: TV8CreateParams;
  RT    : IV8Runtime;
  Ctx   : IV8Context;
  P     : PWideChar;
  HR    : HResult;
begin
  inherited Create;
  FHosts := TList.Create;

  FillChar(Params, SizeOf(Params), 0);
  Params.structSize := SizeOf(TV8CreateParams);
  if aMaxHeapMB > 0 then Params.maxHeapBytes := aMaxHeapMB * 1024 * 1024;
  if aFlags <> '' then Params.Flags := PWideChar(aFlags);

  HR := V8DLL_CreateRuntimeEx(Params, RT);
  if Failed(HR) then raise Exception.CreateFmt('创建 V8 运行时失败（0x%.8x）', [Cardinal(HR)]);
  FRuntime := RT;

  HR := FRuntime.CreateContext(Ctx);
  if Failed(HR) then raise Exception.Create('创建 V8 上下文失败');
  FContext := Ctx;

  P := nil;
  if Succeeded(FRuntime.GetVersionString(P)) and (P <> nil) then
  begin
    FVersion := string(P);
    V8DLL_FreeString(P);
  end;
end;

destructor TV8Engine.Destroy;
var
  I: Integer;
begin
  FContext := nil;
  FRuntime := nil;
  if FHosts <> nil then
  begin
    for I := 0 to FHosts.Count - 1 do TV8HostEntry(FHosts[I]).Free;
    FreeAndNil(FHosts);
  end;
  inherited Destroy;
end;

procedure TV8Engine.Check(aResult: HResult; const aWhat: string);
begin
  if Failed(aResult) then raise Exception.CreateFmt('%s 失败（0x%.8x）：%s', [aWhat, Cardinal(aResult), LastError]);
end;

function TV8Engine.Exec(const aCode, aName: string): Boolean;
begin
  Result := Succeeded(FContext.Execute(PWideChar(aCode), PWideChar(aName)));
end;

function TV8Engine.EvalStr(const aCode, aName: string): string;
var
  P: PWideChar;
begin
  P := nil;
  if Failed(FContext.EvaluateString(PWideChar(aCode), PWideChar(aName), P)) then raise Exception.Create('脚本求值失败：' + LastError);
  try
    if P = nil then
      Result := ''
    else
      Result := string(P);
  finally
    if P <> nil then
      V8DLL_FreeString(P);
  end;
end;

function TV8Engine.EvalNum(const aCode, aName: string): Double;
begin
  if Failed(FContext.EvaluateNumber(PWideChar(aCode), PWideChar(aName), Result)) then raise Exception.Create('脚本求值失败：' + LastError);
end;

function TV8Engine.EvalBool(const aCode, aName: string): Boolean;
var
  B: LongBool;
begin
  if Failed(FContext.EvaluateBoolean(PWideChar(aCode), PWideChar(aName), B)) then raise Exception.Create('脚本求值失败：' + LastError);
  Result := B;
end;

function TV8Engine.EvalJson(const aCode: string; out aKind: TV8Kind; const aName: string): string;
var
  P: PWideChar;
  K: Integer;
begin
  P := nil;
  K := 0;
  if Failed(FContext.Evaluate(PWideChar(aCode), PWideChar(aName), K, P)) then raise Exception.Create('脚本求值失败：' + LastError);
  try
    aKind := TV8Kind(K);
    if P = nil then
      Result := 'null'
    else
      Result := string(P);
  finally
    if P <> nil then
      V8DLL_FreeString(P);
  end;
end;

function TV8Engine.EvalJson(const aCode, aName: string): string;
var
  K: TV8Kind;
begin
  Result := EvalJson(aCode, K, aName);
end;

procedure TV8Engine.SetGlobal(const aName, aJson: string);
begin
  Check(FContext.SetGlobal(PWideChar(aName), PWideChar(aJson)), '设置全局变量');
end;

function TV8Engine.GetGlobal(const aName: string): string;
var
  P: PWideChar;
  K: Integer;
begin
  P := nil;
  K := 0;
  Check(FContext.GetGlobal(PWideChar(aName), K, P), '读取全局变量');
  try
    if P = nil then
      Result := 'null'
    else
      Result := string(P);
  finally
    if P <> nil then
      V8DLL_FreeString(P);
  end;
end;

function TV8Engine.Call(const aFuncName, aArgsJson: string): string;
var
  P     : PWideChar;
  K     : Integer;
  ArgPtr: PWideChar;
begin
  P := nil;
  K := 0;
  if aArgsJson = '' then
    ArgPtr := nil
  else
    ArgPtr := PWideChar(aArgsJson);
  if Failed(FContext.CallFunction(PWideChar(aFuncName), ArgPtr, K, P)) then raise Exception.Create('调用函数失败：' + LastError);
  try
    if P = nil then
      Result := 'null'
    else
      Result := string(P);
  finally
    if P <> nil then
      V8DLL_FreeString(P);
  end;
end;

procedure TV8Engine.RegisterFunction(const aName: string; aFunc: TV8HostFuncEvent);
var
  Entry: TV8HostEntry;
begin
  Entry      := TV8HostEntry.Create;
  Entry.Name := aName;
  Entry.Func := aFunc;
  FHosts.Add(Entry);
  Check(FContext.RegisterFunction(PWideChar(aName), V8HostCallback, Entry), '注册宿主函数');
end;

function TV8Engine.LastError: string;
var
  P: PWideChar;
begin
  P := nil;
  if Failed(FContext.GetLastErrorMessage(P)) or (P = nil) then Exit('');
  
  try
    Result := string(P);
  finally
    V8DLL_FreeString(P);
  end;
end;

procedure TV8Engine.ClearLastError;
begin
  FContext.ClearLastError;
end;

procedure TV8Engine.CollectGarbage;
begin
  FRuntime.CollectGarbage;
end;

function V8Version: string;
var
  P: PWideChar;
begin
  P := nil;
  if Failed(V8DLL_GetVersionString(P)) or (P = nil) then Exit('');
  
  try
    Result := string(P);
  finally
    V8DLL_FreeString(P);
  end;
end;

end.
