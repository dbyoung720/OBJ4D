unit zstd;
// ==============================================================================
// zstd.pas - Delphi 13.2 static-link bindings for zstd 1.6.0 + zlib 1.4 + lz4 1.12.0
//
// Statically links the COFF objects to Delphi.
// Supports Win32 (x86) and Win64 (x64).
// ==============================================================================

interface

uses System.SysUtils, System.Math;

type
  ZSTD_ErrorCode = Integer;
  PZSTD_InBuffer = ^ZSTD_InBuffer;

  ZSTD_InBuffer = record
    Src: Pointer;
    Size: NativeUInt;
    Pos: NativeUInt;
  end;

  PZSTD_OutBuffer = ^ZSTD_OutBuffer;

  ZSTD_OutBuffer = record
    Dst: Pointer;
    Size: NativeUInt;
    Pos: NativeUInt;
  end;

  ZSTD_EndDirective = (ZSTD_e_continue, ZSTD_e_flush, ZSTD_e_end);

  // ----- version / info ---------------------------------------------------------
function ZSTD_versionNumber: Cardinal; cdecl;
function ZSTD_versionString: PAnsiChar; cdecl;
function ZSTD_maxCLevel: Integer; cdecl;

// ----- error handling ---------------------------------------------------------
function ZSTD_isError(Result: NativeUInt): Cardinal; cdecl;
function ZSTD_getErrorCode(Result: NativeUInt): ZSTD_ErrorCode; cdecl;
function ZSTD_getErrorName(Result: NativeUInt): PAnsiChar; cdecl;

// ----- simple one-shot API ----------------------------------------------------
function ZSTD_compressBound(SrcSize: NativeUInt): NativeUInt; cdecl;
function ZSTD_compress(Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; CompressionLevel: Integer): NativeUInt; cdecl;
function ZSTD_decompress(Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; CompressedSize: NativeUInt): NativeUInt; cdecl;

// ----- context API ------------------------------------------------------------
function ZSTD_createCCtx: Pointer; cdecl;
function ZSTD_freeCCtx(Cctx: Pointer): NativeUInt; cdecl;
function ZSTD_compressCCtx(Cctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; CompressionLevel: Integer): NativeUInt; cdecl;
function ZSTD_createDCtx: Pointer; cdecl;
function ZSTD_freeDCtx(Dctx: Pointer): NativeUInt; cdecl;
function ZSTD_decompressDCtx(Dctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt): NativeUInt; cdecl;

// ----- streaming API (ZSTD_CStream / ZSTD_DStream) ---------------------------
function ZSTD_createCStream: Pointer; cdecl;
function ZSTD_freeCStream(Zcs: Pointer): NativeUInt; cdecl;
function ZSTD_initCStream(Zcs: Pointer; CompressionLevel: Integer): NativeUInt; cdecl;
function ZSTD_compressStream(Zcs: Pointer; Output: PZSTD_OutBuffer; Input: PZSTD_InBuffer): NativeUInt; cdecl;
function ZSTD_flushStream(Zcs: Pointer; Output: PZSTD_OutBuffer): NativeUInt; cdecl;
function ZSTD_endStream(Zcs: Pointer; Output: PZSTD_OutBuffer): NativeUInt; cdecl;
function ZSTD_CStreamInSize: NativeUInt; cdecl;
function ZSTD_CStreamOutSize: NativeUInt; cdecl;
function ZSTD_createDStream: Pointer; cdecl;
function ZSTD_freeDStream(Zds: Pointer): NativeUInt; cdecl;
function ZSTD_initDStream(Zds: Pointer): NativeUInt; cdecl;
function ZSTD_decompressStream(Zds: Pointer; Output: PZSTD_OutBuffer; Input: PZSTD_InBuffer): NativeUInt; cdecl;
function ZSTD_DStreamInSize: NativeUInt; cdecl;
function ZSTD_DStreamOutSize: NativeUInt; cdecl;

// ----- modern streaming API (ZSTD_compressStream2) ---------------------------
function ZSTD_compressStream2(Cctx: Pointer; Output: PZSTD_OutBuffer; Input: PZSTD_InBuffer; EndOp: ZSTD_EndDirective): NativeUInt; cdecl;

// ----- dictionary API ---------------------------------------------------------
function ZSTD_createCDict(DictBuffer: Pointer; DictSize: NativeUInt; CompressionLevel: Integer): Pointer; cdecl;
function ZSTD_freeCDict(CDict: Pointer): NativeUInt; cdecl;
function ZSTD_compress_usingCDict(Cctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; CDict: Pointer): NativeUInt; cdecl;
function ZSTD_createDDict(DictBuffer: Pointer; DictSize: NativeUInt): Pointer; cdecl;
function ZSTD_freeDDict(DDict: Pointer): NativeUInt; cdecl;
function ZSTD_decompress_usingDDict(Dctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; DDict: Pointer): NativeUInt; cdecl;
function ZSTD_getDictID_fromDict(Dict: Pointer; DictSize: NativeUInt): Cardinal; cdecl;
function ZDICT_isError(ErrorCode: NativeUInt): Cardinal; cdecl;
function ZDICT_getErrorName(ErrorCode: NativeUInt): PAnsiChar; cdecl;
function ZDICT_getDictID(DictBuffer: Pointer; DictSize: NativeUInt): Cardinal; cdecl;
function ZDICT_trainFromBuffer(DictBuffer: Pointer; DictBufferCapacity: NativeUInt; SamplesBuffer: Pointer; SamplesSizes: PNativeUInt; NbSamples: Cardinal): NativeUInt; cdecl;

// ==============================================================================
// ZLIB
// ==============================================================================

const
  ZLIB_VERSION          = '1.4.0.1-motley';
  Z_NO_FLUSH            = 0;
  Z_FINISH              = 4;
  Z_OK                  = 0;
  Z_STREAM_END          = 1;
  Z_BEST_SPEED          = 1;
  Z_BEST_COMPRESSION    = 9;
  Z_DEFAULT_COMPRESSION = -1;

type
  PZStream = ^ZStream;

  ZStream = record
    NextIn: PByte;
    AvailIn: Cardinal;
    TotalIn: Cardinal;
    NextOut: PByte;
    AvailOut: Cardinal;
    TotalOut: Cardinal;
    Msg: PAnsiChar;
    State: Pointer;
    ZAlloc: Pointer;
    ZFree: Pointer;
    Opaque: Pointer;
    DataType: Integer;
    Adler: Cardinal;
    Reserved: Cardinal;
  end;

function zlibVersion: PAnsiChar; cdecl;
function zError(Err: Integer): PAnsiChar; cdecl;
function compressBound(SourceLen: Cardinal): Cardinal; cdecl;
function compress(Dest: PByte; var DestLen: Cardinal; Source: PByte; SourceLen: Cardinal): Integer; cdecl;
function compress2(Dest: PByte; var DestLen: Cardinal; Source: PByte; SourceLen: Cardinal; Level: Integer): Integer; cdecl;
function uncompress(Dest: PByte; var DestLen: Cardinal; Source: PByte; SourceLen: Cardinal): Integer; cdecl;
function crc32(Crc: Cardinal; Buf: PByte; Len: Cardinal): Cardinal; cdecl;
function adler32(Adler: Cardinal; Buf: PByte; Len: Cardinal): Cardinal; cdecl;
function deflateInit_(Strm: PZStream; Level: Integer; Version: PAnsiChar; StreamSize: Integer): Integer; cdecl;
function deflate(Strm: PZStream; Flush: Integer): Integer; cdecl;
function deflateEnd(Strm: PZStream): Integer; cdecl;
function inflateInit_(Strm: PZStream; Version: PAnsiChar; StreamSize: Integer): Integer; cdecl;
function inflate(Strm: PZStream; Flush: Integer): Integer; cdecl;
function inflateEnd(Strm: PZStream): Integer; cdecl;

// convenience wrappers (mirror the zlib macros deflateInit/inflateInit)
function ZlibDeflateInit(var Strm: ZStream; Level: Integer): Integer;
function ZlibInflateInit(var Strm: ZStream): Integer;

// ==============================================================================
// LZ4
// ==============================================================================

function LZ4_versionNumber: Integer; cdecl;
function LZ4_versionString: PAnsiChar; cdecl;
function LZ4_compressBound(InputSize: Integer): Integer; cdecl;
function LZ4_compress_default(Src: PAnsiChar; Dst: PAnsiChar; SrcSize: Integer; DstCapacity: Integer): Integer; cdecl;
function LZ4_decompress_safe(Src: PAnsiChar; Dst: PAnsiChar; CompressedSize: Integer; DstCapacity: Integer): Integer; cdecl;
function LZ4_compress_fast(Src: PAnsiChar; Dst: PAnsiChar; SrcSize: Integer; DstCapacity: Integer; Acceleration: Integer): Integer; cdecl;
function LZ4_compress_HC(Src: PAnsiChar; Dst: PAnsiChar; SrcSize: Integer; DstCapacity: Integer; CompressionLevel: Integer): Integer; cdecl;

// ----- LZ4 frame API ----------------------------------------------------------
function LZ4F_isError(Code: NativeUInt): Cardinal; cdecl;
function LZ4F_getErrorName(Code: NativeUInt): PAnsiChar; cdecl;
function LZ4F_getVersion: Cardinal; cdecl;
function LZ4F_compressFrameBound(SrcSize: NativeUInt; Preferences: Pointer): NativeUInt; cdecl;
function LZ4F_compressFrame(Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; Preferences: Pointer): NativeUInt; cdecl;
function LZ4F_createDecompressionContext(Dctx: Pointer; Version: Cardinal): NativeUInt; cdecl;
function LZ4F_freeDecompressionContext(Dctx: Pointer): NativeUInt; cdecl;
function LZ4F_decompress(Dctx: Pointer; Dst: Pointer; var DstSize: NativeUInt; Src: Pointer; var SrcSize: NativeUInt; Options: Pointer): NativeUInt; cdecl;
function LZ4F_resetDecompressionContext(Dctx: Pointer): Cardinal; cdecl;

// ----- initialization --------------------------------------------------------
function CompressionCrtReady: Integer; cdecl;
procedure CompressionInitialize;

implementation

// ----- link the COFF objects --------------------------------------------------
{$IFDEF WIN32}
{$I .\obj_clang\link_x86.inc}
{$ELSE}
{$I .\obj_clang\link_x64.inc}
{$ENDIF}

// ----- CRT init entry point (from crt_shim.c) ---------------------------------
{$IFDEF WIN32}
procedure CompressionCrtInit(a, f, l: Pointer); cdecl; external name '_CompressionCrtInit';
function CompressionCrtReady: Integer; cdecl; external name '_CompressionCrtReady';
{$ELSE}
procedure CompressionCrtInit(a, f, l: Pointer); cdecl; external name 'CompressionCrtInit';
function CompressionCrtReady: Integer; cdecl; external name 'CompressionCrtReady';
{$ENDIF}

// ----- CRT callback implementations -------------------------------------------
function CmpAlloc(N: NativeUInt): Pointer; cdecl;
begin
  GetMem(Result, N);
end;

procedure CmpFree(P: Pointer); cdecl;
begin
  if P <> nil then FreeMem(P);
end;

function CmpLog10(X: Double): Double; cdecl;
begin
  Result := System.Math.Log10(X);
end;

procedure CompressionInitialize;
begin
  CompressionCrtInit(@CmpAlloc, @CmpFree, @CmpLog10);
end;

// ----- convenience wrappers ---------------------------------------------------
function ZlibDeflateInit(var Strm: ZStream; Level: Integer): Integer;
begin
  Result := deflateInit_(@Strm, Level, PAnsiChar(ZLIB_VERSION), SizeOf(ZStream));
end;

function ZlibInflateInit(var Strm: ZStream): Integer;
begin
  Result := inflateInit_(@Strm, PAnsiChar(ZLIB_VERSION), SizeOf(ZStream));
end;

// ----- dummy external declarations for the linker ----------------------------
{$IFDEF WIN32}
{$I .\obj_clang\syms_x86.inc}
{$ELSE}
{$I .\obj_clang\syms_x64.inc}
{$ENDIF}

// ----- external declarations: platform-specific name decoration --------------
{$IFDEF WIN32}
function ZSTD_versionNumber: Cardinal; cdecl; external name '_ZSTD_versionNumber';
function ZSTD_versionString: PAnsiChar; cdecl; external name '_ZSTD_versionString';
function ZSTD_maxCLevel: Integer; cdecl; external name '_ZSTD_maxCLevel';
function ZSTD_isError(Result: NativeUInt): Cardinal; cdecl; external name '_ZSTD_isError';
function ZSTD_getErrorCode(Result: NativeUInt): ZSTD_ErrorCode; cdecl; external name '_ZSTD_getErrorCode';
function ZSTD_getErrorName(Result: NativeUInt): PAnsiChar; cdecl; external name '_ZSTD_getErrorName';
function ZSTD_compressBound(SrcSize: NativeUInt): NativeUInt; cdecl; external name '_ZSTD_compressBound';
function ZSTD_compress(Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; CompressionLevel: Integer): NativeUInt; cdecl; external name '_ZSTD_compress';
function ZSTD_decompress(Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; CompressedSize: NativeUInt): NativeUInt; cdecl; external name '_ZSTD_decompress';
function ZSTD_createCCtx: Pointer; cdecl; external name '_ZSTD_createCCtx';
function ZSTD_freeCCtx(Cctx: Pointer): NativeUInt; cdecl; external name '_ZSTD_freeCCtx';
function ZSTD_compressCCtx(Cctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; CompressionLevel: Integer): NativeUInt; cdecl; external name '_ZSTD_compressCCtx';
function ZSTD_createDCtx: Pointer; cdecl; external name '_ZSTD_createDCtx';
function ZSTD_freeDCtx(Dctx: Pointer): NativeUInt; cdecl; external name '_ZSTD_freeDCtx';
function ZSTD_decompressDCtx(Dctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt): NativeUInt; cdecl; external name '_ZSTD_decompressDCtx';
function ZSTD_createCStream: Pointer; cdecl; external name '_ZSTD_createCStream';
function ZSTD_freeCStream(Zcs: Pointer): NativeUInt; cdecl; external name '_ZSTD_freeCStream';
function ZSTD_initCStream(Zcs: Pointer; CompressionLevel: Integer): NativeUInt; cdecl; external name '_ZSTD_initCStream';
function ZSTD_compressStream(Zcs: Pointer; Output: PZSTD_OutBuffer; Input: PZSTD_InBuffer): NativeUInt; cdecl; external name '_ZSTD_compressStream';
function ZSTD_flushStream(Zcs: Pointer; Output: PZSTD_OutBuffer): NativeUInt; cdecl; external name '_ZSTD_flushStream';
function ZSTD_endStream(Zcs: Pointer; Output: PZSTD_OutBuffer): NativeUInt; cdecl; external name '_ZSTD_endStream';
function ZSTD_CStreamInSize: NativeUInt; cdecl; external name '_ZSTD_CStreamInSize';
function ZSTD_CStreamOutSize: NativeUInt; cdecl; external name '_ZSTD_CStreamOutSize';
function ZSTD_createDStream: Pointer; cdecl; external name '_ZSTD_createDStream';
function ZSTD_freeDStream(Zds: Pointer): NativeUInt; cdecl; external name '_ZSTD_freeDStream';
function ZSTD_initDStream(Zds: Pointer): NativeUInt; cdecl; external name '_ZSTD_initDStream';
function ZSTD_decompressStream(Zds: Pointer; Output: PZSTD_OutBuffer; Input: PZSTD_InBuffer): NativeUInt; cdecl; external name '_ZSTD_decompressStream';
function ZSTD_DStreamInSize: NativeUInt; cdecl; external name '_ZSTD_DStreamInSize';
function ZSTD_DStreamOutSize: NativeUInt; cdecl; external name '_ZSTD_DStreamOutSize';
function ZSTD_compressStream2(Cctx: Pointer; Output: PZSTD_OutBuffer; Input: PZSTD_InBuffer; EndOp: ZSTD_EndDirective): NativeUInt; cdecl; external name '_ZSTD_compressStream2';
function ZSTD_createCDict(DictBuffer: Pointer; DictSize: NativeUInt; CompressionLevel: Integer): Pointer; cdecl; external name '_ZSTD_createCDict';
function ZSTD_freeCDict(CDict: Pointer): NativeUInt; cdecl; external name '_ZSTD_freeCDict';
function ZSTD_compress_usingCDict(Cctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; CDict: Pointer): NativeUInt; cdecl; external name '_ZSTD_compress_usingCDict';
function ZSTD_createDDict(DictBuffer: Pointer; DictSize: NativeUInt): Pointer; cdecl; external name '_ZSTD_createDDict';
function ZSTD_freeDDict(DDict: Pointer): NativeUInt; cdecl; external name '_ZSTD_freeDDict';
function ZSTD_decompress_usingDDict(Dctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; DDict: Pointer): NativeUInt; cdecl; external name '_ZSTD_decompress_usingDDict';
function ZSTD_getDictID_fromDict(Dict: Pointer; DictSize: NativeUInt): Cardinal; cdecl; external name '_ZSTD_getDictID_fromDict';
function ZDICT_isError(ErrorCode: NativeUInt): Cardinal; cdecl; external name '_ZDICT_isError';
function ZDICT_getErrorName(ErrorCode: NativeUInt): PAnsiChar; cdecl; external name '_ZDICT_getErrorName';
function ZDICT_getDictID(DictBuffer: Pointer; DictSize: NativeUInt): Cardinal; cdecl; external name '_ZDICT_getDictID';
function ZDICT_trainFromBuffer(DictBuffer: Pointer; DictBufferCapacity: NativeUInt; SamplesBuffer: Pointer; SamplesSizes: PNativeUInt; NbSamples: Cardinal): NativeUInt; cdecl; external name '_ZDICT_trainFromBuffer';

function zlibVersion: PAnsiChar; cdecl; external name '_zlibVersion';
function zError(Err: Integer): PAnsiChar; cdecl; external name '_zError';
function compressBound(SourceLen: Cardinal): Cardinal; cdecl; external name '_compressBound';
function compress(Dest: PByte; var DestLen: Cardinal; Source: PByte; SourceLen: Cardinal): Integer; cdecl; external name '_compress';
function compress2(Dest: PByte; var DestLen: Cardinal; Source: PByte; SourceLen: Cardinal; Level: Integer): Integer; cdecl; external name '_compress2';
function uncompress(Dest: PByte; var DestLen: Cardinal; Source: PByte; SourceLen: Cardinal): Integer; cdecl; external name '_uncompress';
function crc32(Crc: Cardinal; Buf: PByte; Len: Cardinal): Cardinal; cdecl; external name '_crc32';
function adler32(Adler: Cardinal; Buf: PByte; Len: Cardinal): Cardinal; cdecl; external name '_adler32';
function deflateInit_(Strm: PZStream; Level: Integer; Version: PAnsiChar; StreamSize: Integer): Integer; cdecl; external name '_deflateInit_';
function deflate(Strm: PZStream; Flush: Integer): Integer; cdecl; external name '_deflate';
function deflateEnd(Strm: PZStream): Integer; cdecl; external name '_deflateEnd';
function inflateInit_(Strm: PZStream; Version: PAnsiChar; StreamSize: Integer): Integer; cdecl; external name '_inflateInit_';
function inflate(Strm: PZStream; Flush: Integer): Integer; cdecl; external name '_inflate';
function inflateEnd(Strm: PZStream): Integer; cdecl; external name '_inflateEnd';

function LZ4_versionNumber: Integer; cdecl; external name '_LZ4_versionNumber';
function LZ4_versionString: PAnsiChar; cdecl; external name '_LZ4_versionString';
function LZ4_compressBound(InputSize: Integer): Integer; cdecl; external name '_LZ4_compressBound';
function LZ4_compress_default(Src: PAnsiChar; Dst: PAnsiChar; SrcSize: Integer; DstCapacity: Integer): Integer; cdecl; external name '_LZ4_compress_default';
function LZ4_decompress_safe(Src: PAnsiChar; Dst: PAnsiChar; CompressedSize: Integer; DstCapacity: Integer): Integer; cdecl; external name '_LZ4_decompress_safe';
function LZ4_compress_fast(Src: PAnsiChar; Dst: PAnsiChar; SrcSize: Integer; DstCapacity: Integer; Acceleration: Integer): Integer; cdecl; external name '_LZ4_compress_fast';
function LZ4_compress_HC(Src: PAnsiChar; Dst: PAnsiChar; SrcSize: Integer; DstCapacity: Integer; CompressionLevel: Integer): Integer; cdecl; external name '_LZ4_compress_HC';
function LZ4F_isError(Code: NativeUInt): Cardinal; cdecl; external name '_LZ4F_isError';
function LZ4F_getErrorName(Code: NativeUInt): PAnsiChar; cdecl; external name '_LZ4F_getErrorName';
function LZ4F_getVersion: Cardinal; cdecl; external name '_LZ4F_getVersion';
function LZ4F_compressFrameBound(SrcSize: NativeUInt; Preferences: Pointer): NativeUInt; cdecl; external name '_LZ4F_compressFrameBound';
function LZ4F_compressFrame(Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; Preferences: Pointer): NativeUInt; cdecl; external name '_LZ4F_compressFrame';
function LZ4F_createDecompressionContext(Dctx: Pointer; Version: Cardinal): NativeUInt; cdecl; external name '_LZ4F_createDecompressionContext';
function LZ4F_freeDecompressionContext(Dctx: Pointer): NativeUInt; cdecl; external name '_LZ4F_freeDecompressionContext';
function LZ4F_decompress(Dctx: Pointer; Dst: Pointer; var DstSize: NativeUInt; Src: Pointer; var SrcSize: NativeUInt; Options: Pointer): NativeUInt; cdecl; external name '_LZ4F_decompress';
function LZ4F_resetDecompressionContext(Dctx: Pointer): Cardinal; cdecl; external name '_LZ4F_resetDecompressionContext';

{$ELSE}
function ZSTD_versionNumber: Cardinal; cdecl; external name 'ZSTD_versionNumber';
function ZSTD_versionString: PAnsiChar; cdecl; external name 'ZSTD_versionString';
function ZSTD_maxCLevel: Integer; cdecl; external name 'ZSTD_maxCLevel';
function ZSTD_isError(Result: NativeUInt): Cardinal; cdecl; external name 'ZSTD_isError';
function ZSTD_getErrorCode(Result: NativeUInt): ZSTD_ErrorCode; cdecl; external name 'ZSTD_getErrorCode';
function ZSTD_getErrorName(Result: NativeUInt): PAnsiChar; cdecl; external name 'ZSTD_getErrorName';
function ZSTD_compressBound(SrcSize: NativeUInt): NativeUInt; cdecl; external name 'ZSTD_compressBound';
function ZSTD_compress(Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; CompressionLevel: Integer): NativeUInt; cdecl; external name 'ZSTD_compress';
function ZSTD_decompress(Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; CompressedSize: NativeUInt): NativeUInt; cdecl; external name 'ZSTD_decompress';
function ZSTD_createCCtx: Pointer; cdecl; external name 'ZSTD_createCCtx';
function ZSTD_freeCCtx(Cctx: Pointer): NativeUInt; cdecl; external name 'ZSTD_freeCCtx';
function ZSTD_compressCCtx(Cctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; CompressionLevel: Integer): NativeUInt; cdecl; external name 'ZSTD_compressCCtx';
function ZSTD_createDCtx: Pointer; cdecl; external name 'ZSTD_createDCtx';
function ZSTD_freeDCtx(Dctx: Pointer): NativeUInt; cdecl; external name 'ZSTD_freeDCtx';
function ZSTD_decompressDCtx(Dctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt): NativeUInt; cdecl; external name 'ZSTD_decompressDCtx';
function ZSTD_createCStream: Pointer; cdecl; external name 'ZSTD_createCStream';
function ZSTD_freeCStream(Zcs: Pointer): NativeUInt; cdecl; external name 'ZSTD_freeCStream';
function ZSTD_initCStream(Zcs: Pointer; CompressionLevel: Integer): NativeUInt; cdecl; external name 'ZSTD_initCStream';
function ZSTD_compressStream(Zcs: Pointer; Output: PZSTD_OutBuffer; Input: PZSTD_InBuffer): NativeUInt; cdecl; external name 'ZSTD_compressStream';
function ZSTD_flushStream(Zcs: Pointer; Output: PZSTD_OutBuffer): NativeUInt; cdecl; external name 'ZSTD_flushStream';
function ZSTD_endStream(Zcs: Pointer; Output: PZSTD_OutBuffer): NativeUInt; cdecl; external name 'ZSTD_endStream';
function ZSTD_CStreamInSize: NativeUInt; cdecl; external name 'ZSTD_CStreamInSize';
function ZSTD_CStreamOutSize: NativeUInt; cdecl; external name 'ZSTD_CStreamOutSize';
function ZSTD_createDStream: Pointer; cdecl; external name 'ZSTD_createDStream';
function ZSTD_freeDStream(Zds: Pointer): NativeUInt; cdecl; external name 'ZSTD_freeDStream';
function ZSTD_initDStream(Zds: Pointer): NativeUInt; cdecl; external name 'ZSTD_initDStream';
function ZSTD_decompressStream(Zds: Pointer; Output: PZSTD_OutBuffer; Input: PZSTD_InBuffer): NativeUInt; cdecl; external name 'ZSTD_decompressStream';
function ZSTD_DStreamInSize: NativeUInt; cdecl; external name 'ZSTD_DStreamInSize';
function ZSTD_DStreamOutSize: NativeUInt; cdecl; external name 'ZSTD_DStreamOutSize';
function ZSTD_compressStream2(Cctx: Pointer; Output: PZSTD_OutBuffer; Input: PZSTD_InBuffer; EndOp: ZSTD_EndDirective): NativeUInt; cdecl; external name 'ZSTD_compressStream2';
function ZSTD_createCDict(DictBuffer: Pointer; DictSize: NativeUInt; CompressionLevel: Integer): Pointer; cdecl; external name 'ZSTD_createCDict';
function ZSTD_freeCDict(CDict: Pointer): NativeUInt; cdecl; external name 'ZSTD_freeCDict';
function ZSTD_compress_usingCDict(Cctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; CDict: Pointer): NativeUInt; cdecl; external name 'ZSTD_compress_usingCDict';
function ZSTD_createDDict(DictBuffer: Pointer; DictSize: NativeUInt): Pointer; cdecl; external name 'ZSTD_createDDict';
function ZSTD_freeDDict(DDict: Pointer): NativeUInt; cdecl; external name 'ZSTD_freeDDict';
function ZSTD_decompress_usingDDict(Dctx: Pointer; Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; DDict: Pointer): NativeUInt; cdecl; external name 'ZSTD_decompress_usingDDict';
function ZSTD_getDictID_fromDict(Dict: Pointer; DictSize: NativeUInt): Cardinal; cdecl; external name 'ZSTD_getDictID_fromDict';
function ZDICT_isError(ErrorCode: NativeUInt): Cardinal; cdecl; external name 'ZDICT_isError';
function ZDICT_getErrorName(ErrorCode: NativeUInt): PAnsiChar; cdecl; external name 'ZDICT_getErrorName';
function ZDICT_getDictID(DictBuffer: Pointer; DictSize: NativeUInt): Cardinal; cdecl; external name 'ZDICT_getDictID';
function ZDICT_trainFromBuffer(DictBuffer: Pointer; DictBufferCapacity: NativeUInt; SamplesBuffer: Pointer; SamplesSizes: PNativeUInt; NbSamples: Cardinal): NativeUInt; cdecl; external name 'ZDICT_trainFromBuffer';

function zlibVersion: PAnsiChar; cdecl; external name 'zlibVersion';
function zError(Err: Integer): PAnsiChar; cdecl; external name 'zError';
function compressBound(SourceLen: Cardinal): Cardinal; cdecl; external name 'compressBound';
function compress(Dest: PByte; var DestLen: Cardinal; Source: PByte; SourceLen: Cardinal): Integer; cdecl; external name 'compress';
function compress2(Dest: PByte; var DestLen: Cardinal; Source: PByte; SourceLen: Cardinal; Level: Integer): Integer; cdecl; external name 'compress2';
function uncompress(Dest: PByte; var DestLen: Cardinal; Source: PByte; SourceLen: Cardinal): Integer; cdecl; external name 'uncompress';
function crc32(Crc: Cardinal; Buf: PByte; Len: Cardinal): Cardinal; cdecl; external name 'crc32';
function adler32(Adler: Cardinal; Buf: PByte; Len: Cardinal): Cardinal; cdecl; external name 'adler32';
function deflateInit_(Strm: PZStream; Level: Integer; Version: PAnsiChar; StreamSize: Integer): Integer; cdecl; external name 'deflateInit_';
function deflate(Strm: PZStream; Flush: Integer): Integer; cdecl; external name 'deflate';
function deflateEnd(Strm: PZStream): Integer; cdecl; external name 'deflateEnd';
function inflateInit_(Strm: PZStream; Version: PAnsiChar; StreamSize: Integer): Integer; cdecl; external name 'inflateInit_';
function inflate(Strm: PZStream; Flush: Integer): Integer; cdecl; external name 'inflate';
function inflateEnd(Strm: PZStream): Integer; cdecl; external name 'inflateEnd';

function LZ4_versionNumber: Integer; cdecl; external name 'LZ4_versionNumber';
function LZ4_versionString: PAnsiChar; cdecl; external name 'LZ4_versionString';
function LZ4_compressBound(InputSize: Integer): Integer; cdecl; external name 'LZ4_compressBound';
function LZ4_compress_default(Src: PAnsiChar; Dst: PAnsiChar; SrcSize: Integer; DstCapacity: Integer): Integer; cdecl; external name 'LZ4_compress_default';
function LZ4_decompress_safe(Src: PAnsiChar; Dst: PAnsiChar; CompressedSize: Integer; DstCapacity: Integer): Integer; cdecl; external name 'LZ4_decompress_safe';
function LZ4_compress_fast(Src: PAnsiChar; Dst: PAnsiChar; SrcSize: Integer; DstCapacity: Integer; Acceleration: Integer): Integer; cdecl; external name 'LZ4_compress_fast';
function LZ4_compress_HC(Src: PAnsiChar; Dst: PAnsiChar; SrcSize: Integer; DstCapacity: Integer; CompressionLevel: Integer): Integer; cdecl; external name 'LZ4_compress_HC';
function LZ4F_isError(Code: NativeUInt): Cardinal; cdecl; external name 'LZ4F_isError';
function LZ4F_getErrorName(Code: NativeUInt): PAnsiChar; cdecl; external name 'LZ4F_getErrorName';
function LZ4F_getVersion: Cardinal; cdecl; external name 'LZ4F_getVersion';
function LZ4F_compressFrameBound(SrcSize: NativeUInt; Preferences: Pointer): NativeUInt; cdecl; external name 'LZ4F_compressFrameBound';
function LZ4F_compressFrame(Dst: Pointer; DstCapacity: NativeUInt; Src: Pointer; SrcSize: NativeUInt; Preferences: Pointer): NativeUInt; cdecl; external name 'LZ4F_compressFrame';
function LZ4F_createDecompressionContext(Dctx: Pointer; Version: Cardinal): NativeUInt; cdecl; external name 'LZ4F_createDecompressionContext';
function LZ4F_freeDecompressionContext(Dctx: Pointer): NativeUInt; cdecl; external name 'LZ4F_freeDecompressionContext';
function LZ4F_decompress(Dctx: Pointer; Dst: Pointer; var DstSize: NativeUInt; Src: Pointer; var SrcSize: NativeUInt; Options: Pointer): NativeUInt; cdecl; external name 'LZ4F_decompress';
function LZ4F_resetDecompressionContext(Dctx: Pointer): Cardinal; cdecl; external name 'LZ4F_resetDecompressionContext';

{$ENDIF}

initialization
  CompressionInitialize;

end.
