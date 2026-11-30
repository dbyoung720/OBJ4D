unit Lua;

interface

type
  lua_State        = Pointer;
  PLuaState        = ^lua_State;
  lua_Number       = Double;
  lua_Integer      = Int64;
  lua_Unsigned     = UInt64;
  lua_CFunction    = function(L: lua_State): Integer; cdecl;
  lua_Hook         = procedure(L: lua_State; ar: Pointer); cdecl;
  lua_Alloc        = function(ud, ptr: Pointer; osize, nsize: NativeUInt): Pointer; cdecl;

  luaL_Reg = record
    name: PAnsiChar;
    func: lua_CFunction;
  end;
  PLuaL_Reg = ^luaL_Reg;

  lua_Debug = record
    event: Integer;
    name: PAnsiChar;
    namewhat: PAnsiChar;
    what: PAnsiChar;
    source: PAnsiChar;
    srclen: NativeUInt;
    currentline: Integer;
    linedefined: Integer;
    lastlinedefined: Integer;
    nups: Byte;
    nparams: Byte;
    isvararg: AnsiChar;
    extraargs: Byte;
    istailcall: AnsiChar;
    ftransfer: Integer;
    ntransfer: Integer;
    short_src: array[0..59] of AnsiChar;
    i_ci: Pointer;
  end;
  PLuaDebug = ^lua_Debug;

const
  LUA_OK        = 0;
  LUA_YIELD     = 1;
  LUA_ERRRUN    = 2;
  LUA_ERRSYNTAX = 3;
  LUA_ERRMEM    = 4;
  LUA_ERRERR    = 5;
  LUA_ERRFILE   = 6;
  LUA_MULTRET   = -1;
  LUA_REGISTRYINDEX = -1073742823;  { -(MAXINT div 2 + 1000) }

  LUA_TNONE          = -1;
  LUA_TNIL           = 0;
  LUA_TBOOLEAN       = 1;
  LUA_TLIGHTUSERDATA = 2;
  LUA_TNUMBER        = 3;
  LUA_TSTRING        = 4;
  LUA_TTABLE         = 5;
  LUA_TFUNCTION      = 6;
  LUA_TUSERDATA      = 7;
  LUA_TTHREAD        = 8;

  LUA_OPADD   = 0;  LUA_OPSUB  = 1;  LUA_OPMUL  = 2;  LUA_OPMOD  = 3;
  LUA_OPPOW   = 4;  LUA_OPDIV  = 5;  LUA_OPIDIV = 6;  LUA_OPBAND = 7;
  LUA_OPBOR   = 8;  LUA_OPBXOR = 9;  LUA_OPSHL  = 10; LUA_OPSHR  = 11;
  LUA_OPUNM   = 12; LUA_OPBNOT = 13;

  LUA_OPEQ = 0; LUA_OPLT = 1; LUA_OPLE = 2;

  LUA_GCSTOP      = 0;
  LUA_GCRESTART   = 1;
  LUA_GCCOLLECT   = 2;
  LUA_GCCOUNT     = 3;
  LUA_GCCOUNTB    = 4;
  LUA_GCSTEP      = 5;
  LUA_GCISRUNNING = 6;
  LUA_GCGEN       = 7;
  LUA_GCINC       = 8;

  LUA_VERSION_NUM = 505;
  LUA_RELEASE     = 'Lua 5.5.1';

{$IFDEF WIN32}
function ShimSelfTest: Integer; cdecl; external name '_ShimSelfTest';
{$ELSE}
function ShimSelfTest: Integer; cdecl; external name 'ShimSelfTest';
{$ENDIF}

{ CRT initialization (called automatically in the initialization section) }
{$IFDEF WIN32}
procedure LuaCrtInit(loadlib, getproc, alloc, freemem: Pointer); cdecl; external name '_LuaCrtInit';
{$ELSE}
procedure LuaCrtInit(loadlib, getproc, alloc, freemem: Pointer); cdecl; external name 'LuaCrtInit';
{$ENDIF}

{ state manipulation }
{$IFDEF WIN32}
function  luaL_newstate: lua_State; cdecl; external name '_luaL_newstate';
procedure lua_close(L: lua_State); cdecl; external name '_lua_close';
function  lua_newthread(L: lua_State): lua_State; cdecl; external name '_lua_newthread';
function  lua_atpanic(L: lua_State; panicf: lua_CFunction): lua_CFunction; cdecl; external name '_lua_atpanic';
function  lua_version(L: lua_State): lua_Number; cdecl; external name '_lua_version';
procedure luaL_openselectedlibs(L: lua_State; load, skip: lua_Unsigned); cdecl; external name '_luaL_openselectedlibs';
{$ELSE}
function  luaL_newstate: lua_State; cdecl; external name 'luaL_newstate';
procedure lua_close(L: lua_State); cdecl; external name 'lua_close';
function  lua_newthread(L: lua_State): lua_State; cdecl; external name 'lua_newthread';
function  lua_atpanic(L: lua_State; panicf: lua_CFunction): lua_CFunction; cdecl; external name 'lua_atpanic';
function  lua_version(L: lua_State): lua_Number; cdecl; external name 'lua_version';
procedure luaL_openselectedlibs(L: lua_State; load, skip: lua_Unsigned); cdecl; external name 'luaL_openselectedlibs';
{$ENDIF}

{ stack manipulation }
{$IFDEF WIN32}
function  lua_gettop(L: lua_State): Integer; cdecl; external name '_lua_gettop';
procedure lua_settop(L: lua_State; idx: Integer); cdecl; external name '_lua_settop';
procedure lua_pushvalue(L: lua_State; idx: Integer); cdecl; external name '_lua_pushvalue';
procedure lua_rotate(L: lua_State; idx, n: Integer); cdecl; external name '_lua_rotate';
procedure lua_copy(L: lua_State; fromidx, toidx: Integer); cdecl; external name '_lua_copy';
function  lua_checkstack(L: lua_State; n: Integer): Integer; cdecl; external name '_lua_checkstack';
procedure lua_xmove(LFrom, LTo: lua_State; n: Integer); cdecl; external name '_lua_xmove';
{$ELSE}
function  lua_gettop(L: lua_State): Integer; cdecl; external name 'lua_gettop';
procedure lua_settop(L: lua_State; idx: Integer); cdecl; external name 'lua_settop';
procedure lua_pushvalue(L: lua_State; idx: Integer); cdecl; external name 'lua_pushvalue';
procedure lua_rotate(L: lua_State; idx, n: Integer); cdecl; external name 'lua_rotate';
procedure lua_copy(L: lua_State; fromidx, toidx: Integer); cdecl; external name 'lua_copy';
function  lua_checkstack(L: lua_State; n: Integer): Integer; cdecl; external name 'lua_checkstack';
procedure lua_xmove(LFrom, LTo: lua_State; n: Integer); cdecl; external name 'lua_xmove';
{$ENDIF}

{ access / type }
{$IFDEF WIN32}
function  lua_type(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_type';
function  lua_typename(L: lua_State; tp: Integer): PAnsiChar; cdecl; external name '_lua_typename';
function  lua_isnumber(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_isnumber';
function  lua_isstring(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_isstring';
function  lua_iscfunction(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_iscfunction';
function  lua_isinteger(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_isinteger';
function  lua_isuserdata(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_isuserdata';
function  lua_tonumberx(L: lua_State; idx: Integer; isnum: PInteger): lua_Number; cdecl; external name '_lua_tonumberx';
function  lua_tointegerx(L: lua_State; idx: Integer; isnum: PInteger): lua_Integer; cdecl; external name '_lua_tointegerx';
function  lua_toboolean(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_toboolean';
function  lua_tolstring(L: lua_State; idx: Integer; len: PNativeUInt): PAnsiChar; cdecl; external name '_lua_tolstring';
function  lua_rawlen(L: lua_State; idx: Integer): lua_Unsigned; cdecl; external name '_lua_rawlen';
function  lua_tocfunction(L: lua_State; idx: Integer): lua_CFunction; cdecl; external name '_lua_tocfunction';
function  lua_touserdata(L: lua_State; idx: Integer): Pointer; cdecl; external name '_lua_touserdata';
function  lua_tothread(L: lua_State; idx: Integer): lua_State; cdecl; external name '_lua_tothread';
{$ELSE}
function  lua_type(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_type';
function  lua_typename(L: lua_State; tp: Integer): PAnsiChar; cdecl; external name 'lua_typename';
function  lua_isnumber(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_isnumber';
function  lua_isstring(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_isstring';
function  lua_iscfunction(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_iscfunction';
function  lua_isinteger(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_isinteger';
function  lua_isuserdata(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_isuserdata';
function  lua_tonumberx(L: lua_State; idx: Integer; isnum: PInteger): lua_Number; cdecl; external name 'lua_tonumberx';
function  lua_tointegerx(L: lua_State; idx: Integer; isnum: PInteger): lua_Integer; cdecl; external name 'lua_tointegerx';
function  lua_toboolean(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_toboolean';
function  lua_tolstring(L: lua_State; idx: Integer; len: PNativeUInt): PAnsiChar; cdecl; external name 'lua_tolstring';
function  lua_rawlen(L: lua_State; idx: Integer): lua_Unsigned; cdecl; external name 'lua_rawlen';
function  lua_tocfunction(L: lua_State; idx: Integer): lua_CFunction; cdecl; external name 'lua_tocfunction';
function  lua_touserdata(L: lua_State; idx: Integer): Pointer; cdecl; external name 'lua_touserdata';
function  lua_tothread(L: lua_State; idx: Integer): lua_State; cdecl; external name 'lua_tothread';
{$ENDIF}

{ push }
{$IFDEF WIN32}
procedure lua_pushnil(L: lua_State); cdecl; external name '_lua_pushnil';
procedure lua_pushnumber(L: lua_State; n: lua_Number); cdecl; external name '_lua_pushnumber';
procedure lua_pushinteger(L: lua_State; n: lua_Integer); cdecl; external name '_lua_pushinteger';
function  lua_pushlstring(L: lua_State; const s: AnsiChar; len: NativeUInt): PAnsiChar; cdecl; external name '_lua_pushlstring';
function  lua_pushstring(L: lua_State; s: PAnsiChar): PAnsiChar; cdecl; external name '_lua_pushstring';
procedure lua_pushcclosure(L: lua_State; fn: lua_CFunction; n: Integer); cdecl; external name '_lua_pushcclosure';
procedure lua_pushboolean(L: lua_State; b: Integer); cdecl; external name '_lua_pushboolean';
procedure lua_pushlightuserdata(L: lua_State; p: Pointer); cdecl; external name '_lua_pushlightuserdata';
function  lua_pushthread(L: lua_State): Integer; cdecl; external name '_lua_pushthread';
{$ELSE}
procedure lua_pushnil(L: lua_State); cdecl; external name 'lua_pushnil';
procedure lua_pushnumber(L: lua_State; n: lua_Number); cdecl; external name 'lua_pushnumber';
procedure lua_pushinteger(L: lua_State; n: lua_Integer); cdecl; external name 'lua_pushinteger';
function  lua_pushlstring(L: lua_State; const s: AnsiChar; len: NativeUInt): PAnsiChar; cdecl; external name 'lua_pushlstring';
function  lua_pushstring(L: lua_State; s: PAnsiChar): PAnsiChar; cdecl; external name 'lua_pushstring';
procedure lua_pushcclosure(L: lua_State; fn: lua_CFunction; n: Integer); cdecl; external name 'lua_pushcclosure';
procedure lua_pushboolean(L: lua_State; b: Integer); cdecl; external name 'lua_pushboolean';
procedure lua_pushlightuserdata(L: lua_State; p: Pointer); cdecl; external name 'lua_pushlightuserdata';
function  lua_pushthread(L: lua_State): Integer; cdecl; external name 'lua_pushthread';
{$ENDIF}

{ get / set }
{$IFDEF WIN32}
function  lua_getglobal(L: lua_State; name: PAnsiChar): Integer; cdecl; external name '_lua_getglobal';
function  lua_gettable(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_gettable';
function  lua_getfield(L: lua_State; idx: Integer; k: PAnsiChar): Integer; cdecl; external name '_lua_getfield';
function  lua_geti(L: lua_State; idx: Integer; n: lua_Integer): Integer; cdecl; external name '_lua_geti';
function  lua_rawget(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_rawget';
function  lua_rawgeti(L: lua_State; idx: Integer; n: lua_Integer): Integer; cdecl; external name '_lua_rawgeti';
procedure lua_createtable(L: lua_State; narr, nrec: Integer); cdecl; external name '_lua_createtable';
function  lua_newuserdatauv(L: lua_State; sz: NativeUInt; nuvalue: Integer): Pointer; cdecl; external name '_lua_newuserdatauv';
function  lua_getmetatable(L: lua_State; objindex: Integer): Integer; cdecl; external name '_lua_getmetatable';
procedure lua_setglobal(L: lua_State; name: PAnsiChar); cdecl; external name '_lua_setglobal';
procedure lua_settable(L: lua_State; idx: Integer); cdecl; external name '_lua_settable';
procedure lua_setfield(L: lua_State; idx: Integer; k: PAnsiChar); cdecl; external name '_lua_setfield';
procedure lua_seti(L: lua_State; idx: Integer; n: lua_Integer); cdecl; external name '_lua_seti';
procedure lua_rawset(L: lua_State; idx: Integer); cdecl; external name '_lua_rawset';
procedure lua_rawseti(L: lua_State; idx: Integer; n: lua_Integer); cdecl; external name '_lua_rawseti';
function  lua_setmetatable(L: lua_State; objindex: Integer): Integer; cdecl; external name '_lua_setmetatable';
{$ELSE}
function  lua_getglobal(L: lua_State; name: PAnsiChar): Integer; cdecl; external name 'lua_getglobal';
function  lua_gettable(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_gettable';
function  lua_getfield(L: lua_State; idx: Integer; k: PAnsiChar): Integer; cdecl; external name 'lua_getfield';
function  lua_geti(L: lua_State; idx: Integer; n: lua_Integer): Integer; cdecl; external name 'lua_geti';
function  lua_rawget(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_rawget';
function  lua_rawgeti(L: lua_State; idx: Integer; n: lua_Integer): Integer; cdecl; external name 'lua_rawgeti';
procedure lua_createtable(L: lua_State; narr, nrec: Integer); cdecl; external name 'lua_createtable';
function  lua_newuserdatauv(L: lua_State; sz: NativeUInt; nuvalue: Integer): Pointer; cdecl; external name 'lua_newuserdatauv';
function  lua_getmetatable(L: lua_State; objindex: Integer): Integer; cdecl; external name 'lua_getmetatable';
procedure lua_setglobal(L: lua_State; name: PAnsiChar); cdecl; external name 'lua_setglobal';
procedure lua_settable(L: lua_State; idx: Integer); cdecl; external name 'lua_settable';
procedure lua_setfield(L: lua_State; idx: Integer; k: PAnsiChar); cdecl; external name 'lua_setfield';
procedure lua_seti(L: lua_State; idx: Integer; n: lua_Integer); cdecl; external name 'lua_seti';
procedure lua_rawset(L: lua_State; idx: Integer); cdecl; external name 'lua_rawset';
procedure lua_rawseti(L: lua_State; idx: Integer; n: lua_Integer); cdecl; external name 'lua_rawseti';
function  lua_setmetatable(L: lua_State; objindex: Integer): Integer; cdecl; external name 'lua_setmetatable';
{$ENDIF}

{ call / load }
{$IFDEF WIN32}
procedure lua_callk(L: lua_State; nargs, nresults, ctx: Integer; k: Pointer); cdecl; external name '_lua_callk';
function  lua_pcallk(L: lua_State; nargs, nresults, errfunc, ctx: Integer; k: Pointer): Integer; cdecl; external name '_lua_pcallk';
function  luaL_loadstring(L: lua_State; s: PAnsiChar): Integer; cdecl; external name '_luaL_loadstring';
function  luaL_loadfilex(L: lua_State; filename, mode: PAnsiChar): Integer; cdecl; external name '_luaL_loadfilex';
function  luaL_loadbufferx(L: lua_State; buff: PAnsiChar; sz: NativeUInt; name, mode: PAnsiChar): Integer; cdecl; external name '_luaL_loadbufferx';
function  lua_error(L: lua_State): Integer; cdecl; external name '_lua_error';
function  lua_next(L: lua_State; idx: Integer): Integer; cdecl; external name '_lua_next';
procedure lua_concat(L: lua_State; n: Integer); cdecl; external name '_lua_concat';
procedure lua_len(L: lua_State; idx: Integer); cdecl; external name '_lua_len';
function  lua_gc(L: lua_State; what: Integer; data: Integer): Integer; cdecl; external name '_lua_gc';
{$ELSE}
procedure lua_callk(L: lua_State; nargs, nresults, ctx: Integer; k: Pointer); cdecl; external name 'lua_callk';
function  lua_pcallk(L: lua_State; nargs, nresults, errfunc, ctx: Integer; k: Pointer): Integer; cdecl; external name 'lua_pcallk';
function  luaL_loadstring(L: lua_State; s: PAnsiChar): Integer; cdecl; external name 'luaL_loadstring';
function  luaL_loadfilex(L: lua_State; filename, mode: PAnsiChar): Integer; cdecl; external name 'luaL_loadfilex';
function  luaL_loadbufferx(L: lua_State; buff: PAnsiChar; sz: NativeUInt; name, mode: PAnsiChar): Integer; cdecl; external name 'luaL_loadbufferx';
function  lua_error(L: lua_State): Integer; cdecl; external name 'lua_error';
function  lua_next(L: lua_State; idx: Integer): Integer; cdecl; external name 'lua_next';
procedure lua_concat(L: lua_State; n: Integer); cdecl; external name 'lua_concat';
procedure lua_len(L: lua_State; idx: Integer); cdecl; external name 'lua_len';
function  lua_gc(L: lua_State; what: Integer; data: Integer): Integer; cdecl; external name 'lua_gc';
{$ENDIF}

{ C macros / convenience wrappers }
procedure luaL_openlibs(L: lua_State); inline;
procedure lua_call(L: lua_State; nargs, nresults: Integer); inline;
function  lua_pcall(L: lua_State; nargs, nresults, errfunc: Integer): Integer; inline;
function  luaL_loadfile(L: lua_State; filename: PAnsiChar): Integer; inline;
function  luaL_loadbuffer(L: lua_State; buff: PAnsiChar; sz: NativeUInt; name: PAnsiChar): Integer; inline;
procedure lua_pop(L: lua_State; n: Integer); inline;
procedure lua_newtable(L: lua_State); inline;
procedure lua_pushcfunction(L: lua_State; fn: lua_CFunction); inline;
function  lua_tostring(L: lua_State; idx: Integer): PAnsiChar; inline;
function  luaL_dostring(L: lua_State; s: PAnsiChar): Integer; inline;

implementation

{$IFDEF WIN32}
  {$I .\obj\link_x86.inc}
  {$I .\obj\syms_x86.inc}
{$ELSE}
  {$I .\obj\link_x64.inc}
  {$I .\obj\syms_x64.inc}
{$ENDIF}

function LoadLibraryA(lpFileName: PAnsiChar): NativeUInt; stdcall; external 'kernel32.dll' name 'LoadLibraryA';
function GetProcAddress(hModule: NativeUInt; lpProcName: PAnsiChar): Pointer; stdcall; external 'kernel32.dll' name 'GetProcAddress';

function LuaGetMem(size: NativeUInt): Pointer; cdecl;
begin
  GetMem(Result, size);
end;

procedure LuaFreeMem(p: Pointer); cdecl;
begin
  FreeMem(p);
end;

procedure luaL_openlibs(L: lua_State);
begin
  luaL_openselectedlibs(L, High(lua_Unsigned), 0);
end;

procedure lua_call(L: lua_State; nargs, nresults: Integer);
begin
  lua_callk(L, nargs, nresults, 0, nil);
end;

function lua_pcall(L: lua_State; nargs, nresults, errfunc: Integer): Integer;
begin
  Result := lua_pcallk(L, nargs, nresults, errfunc, 0, nil);
end;

function luaL_loadfile(L: lua_State; filename: PAnsiChar): Integer;
begin
  Result := luaL_loadfilex(L, filename, nil);
end;

function luaL_loadbuffer(L: lua_State; buff: PAnsiChar; sz: NativeUInt; name: PAnsiChar): Integer;
begin
  Result := luaL_loadbufferx(L, buff, sz, name, nil);
end;

procedure lua_pop(L: lua_State; n: Integer);
begin
  lua_settop(L, -n - 1);
end;

procedure lua_newtable(L: lua_State);
begin
  lua_createtable(L, 0, 0);
end;

procedure lua_pushcfunction(L: lua_State; fn: lua_CFunction);
begin
  lua_pushcclosure(L, fn, 0);
end;

function lua_tostring(L: lua_State; idx: Integer): PAnsiChar;
begin
  Result := lua_tolstring(L, idx, nil);
end;

function luaL_dostring(L: lua_State; s: PAnsiChar): Integer;
begin
  Result := luaL_loadstring(L, s);
  if Result = LUA_OK then
    Result := lua_pcall(L, 0, LUA_MULTRET, 0);
end;

initialization
  LuaCrtInit(Pointer(@LoadLibraryA), Pointer(@GetProcAddress), Pointer(@LuaGetMem), Pointer(@LuaFreeMem));

end.




