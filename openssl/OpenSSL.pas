unit OpenSSL;
//==============================================================================
// OpenSSL.pas - Delphi 13.2 static-link bindings for OpenSSL 4.x
//
// Statically links the MSVC /MT COFF objects produced by build.ps1.
// Supports Win32 (x86) and Win64 (x64), no OpenSSL DLL required.
//

interface

uses System.SysUtils, Winapi.Windows;

const
  {$IFDEF WIN32}
  OSIPFX = '_';
  {$ELSE}
  OSIPFX = '';
  {$ENDIF}

  OPENSSL_INIT_LOAD_CRYPTO_STRINGS = UInt64($00000002);
  OPENSSL_INIT_ADD_ALL_CIPHERS     = UInt64($00000004);
  OPENSSL_INIT_ADD_ALL_DIGESTS     = UInt64($00000008);
  OPENSSL_INIT_LOAD_CONFIG         = UInt64($00000040);
  OPENSSL_INIT_NO_LOAD_CONFIG      = UInt64($00000080);

type
  PEVP_MD         = Pointer;
  PEVP_CIPHER     = Pointer;
  PEVP_MD_CTX     = Pointer;
  PEVP_CIPHER_CTX = Pointer;
  POSSL_LIB_CTX   = Pointer;
  PENGINE         = Pointer;

//----- initialization ----------------------------------------------------------
function OPENSSL_init_crypto(Opts: UInt64; Settings: Pointer): Integer; cdecl; external name OSIPFX + 'OPENSSL_init_crypto';
procedure OPENSSL_cleanup; cdecl; external name OSIPFX + 'OPENSSL_cleanup';
function OPENSSL_version_major: Cardinal; cdecl; external name OSIPFX + 'OPENSSL_version_major';
function OPENSSL_version_minor: Cardinal; cdecl; external name OSIPFX + 'OPENSSL_version_minor';
function OPENSSL_version_patch: Cardinal; cdecl; external name OSIPFX + 'OPENSSL_version_patch';

procedure OpenSSLInit;

//----- digest (EVP) ------------------------------------------------------------
function EVP_get_digestbyname(Name: PAnsiChar): PEVP_MD; cdecl; external name OSIPFX + 'EVP_get_digestbyname';
function EVP_MD_CTX_new: PEVP_MD_CTX; cdecl;  external name OSIPFX + 'EVP_MD_CTX_new';
procedure EVP_MD_CTX_free(Ctx: PEVP_MD_CTX); cdecl; external name OSIPFX + 'EVP_MD_CTX_free';
function EVP_DigestInit_ex(Ctx: PEVP_MD_CTX; Type_: PEVP_MD; Impl: Pointer): Integer; cdecl; external name OSIPFX + 'EVP_DigestInit_ex';
function EVP_DigestUpdate(Ctx: PEVP_MD_CTX; const Data: Pointer; Count: NativeUInt): Integer; cdecl; external name OSIPFX + 'EVP_DigestUpdate';
function EVP_DigestFinal_ex(Ctx: PEVP_MD_CTX; MD: PByte; var Size: Cardinal): Integer; cdecl; external name OSIPFX + 'EVP_DigestFinal_ex';
function EVP_MD_get_size(MD: PEVP_MD): Integer; cdecl; external name OSIPFX + 'EVP_MD_get_size';

/// <summary>Compute a digest with an EVP algorithm name, e.g. 'SHA256'.</summary>
function EVP_DigestBuf(const Data; Count: NativeUInt; const AlgName: AnsiString; out Digest: TBytes): Boolean;

//----- symmetric cipher (EVP) --------------------------------------------------
function EVP_get_cipherbyname(Name: PAnsiChar): PEVP_CIPHER; cdecl; external name OSIPFX + 'EVP_get_cipherbyname';
function EVP_CIPHER_CTX_new: PEVP_CIPHER_CTX; cdecl; external name OSIPFX + 'EVP_CIPHER_CTX_new';
procedure EVP_CIPHER_CTX_free(Ctx: PEVP_CIPHER_CTX); cdecl; external name OSIPFX + 'EVP_CIPHER_CTX_free';
function EVP_EncryptInit_ex(Ctx: PEVP_CIPHER_CTX; Cipher: PEVP_CIPHER; Impl: Pointer; Key, IV: PByte): Integer; cdecl; external name OSIPFX + 'EVP_EncryptInit_ex';
function EVP_EncryptUpdate(Ctx: PEVP_CIPHER_CTX; Out_: PByte; var OutLen: Integer; const In_: PByte; InLen: Integer): Integer; cdecl; external name OSIPFX + 'EVP_EncryptUpdate';
function EVP_EncryptFinal_ex(Ctx: PEVP_CIPHER_CTX; Out_: PByte; var OutLen: Integer): Integer; cdecl; external name OSIPFX + 'EVP_EncryptFinal_ex';
function EVP_DecryptInit_ex(Ctx: PEVP_CIPHER_CTX; Cipher: PEVP_CIPHER; Impl: Pointer; Key, IV: PByte): Integer; cdecl; external name OSIPFX + 'EVP_DecryptInit_ex';
function EVP_DecryptUpdate(Ctx: PEVP_CIPHER_CTX; Out_: PByte; var OutLen: Integer; const In_: PByte; InLen: Integer): Integer; cdecl; external name OSIPFX + 'EVP_DecryptUpdate';
function EVP_DecryptFinal_ex(Ctx: PEVP_CIPHER_CTX; Out_: PByte; var OutLen: Integer): Integer; cdecl; external name OSIPFX + 'EVP_DecryptFinal_ex';
function EVP_CIPHER_CTX_set_key_length(Ctx: PEVP_CIPHER_CTX; KeyLen: Integer): Integer; cdecl; external name OSIPFX + 'EVP_CIPHER_CTX_set_key_length';
function EVP_aes_128_cbc: PEVP_CIPHER; cdecl; external name OSIPFX + 'EVP_aes_128_cbc';
function EVP_aes_192_cbc: PEVP_CIPHER; cdecl; external name OSIPFX + 'EVP_aes_192_cbc';
function EVP_aes_256_cbc: PEVP_CIPHER; cdecl; external name OSIPFX + 'EVP_aes_256_cbc';
function EVP_aes_128_ecb: PEVP_CIPHER; cdecl; external name OSIPFX + 'EVP_aes_128_ecb';
function EVP_aes_256_ecb: PEVP_CIPHER; cdecl; external name OSIPFX + 'EVP_aes_256_ecb';

//----- RNG / errors / legacy low-level ----------------------------------------
function RAND_bytes(Buf: PByte; Num: Integer): Integer; cdecl; external name OSIPFX + 'RAND_bytes';
function RAND_status: Integer; cdecl; external name OSIPFX + 'RAND_status';
function ERR_get_error: LongWord; cdecl; external name OSIPFX + 'ERR_get_error';
procedure ERR_error_string_n(E: LongWord; Buf: PAnsiChar; Len: NativeUInt); cdecl; external name OSIPFX + 'ERR_error_string_n';
procedure ERR_clear_error; cdecl; external name OSIPFX + 'ERR_clear_error';
function SHA256(const D: Pointer; N: NativeUInt; MD: PByte): PByte; cdecl; external name OSIPFX + 'SHA256';
function SHA1(const D: Pointer; N: NativeUInt; MD: PByte): PByte; cdecl; external name OSIPFX + 'SHA1';
function MD5(const D: Pointer; N: NativeUInt; MD: PByte): PByte; cdecl; external name OSIPFX + 'MD5';

/// <summary>Return the last OpenSSL error as a Delphi string.</summary>
function OpenSSLLastError: string;

//----- internal diagnostics ----------------------------------------------------
// Not part of OpenSSL's API; exposed for the regression test in
// demo\RandProbe.dpr.
//
// They have to be declared here rather than in the test program: Delphi needs a
// Pascal declaration for every symbol a linked object references, and the
// symbols of a {$L}-ed object are only visible inside the unit that contains
// the {$L}.
//
// __alldiv itself is not wrapped: it pops its own arguments (`ret 16`), which a
// Pascal cdecl caller would clean up a second time.  OSShimAllDiv is the plain
// cdecl helper behind it.
function OSShimTime64(T: PInt64): Int64; cdecl; external name OSIPFX + '_time64';
{$IFDEF WIN32}
function OSShimAllDiv(A, B: Int64): Int64; cdecl; external name OSIPFX + 'osimp_alldiv';
function OSShimAllRem(A, B: Int64): Int64; cdecl; external name OSIPFX + 'osimp_allrem';
{$ENDIF}

implementation

{$IFDEF WIN32}
{$I obj\link_x86.inc}
{$I obj\syms_x86.inc}
{$ELSE}
{$I obj\link_x64.inc}
{$I obj\syms_x64.inc}
{$ENDIF}

// The linked shim owns the Win32 __imp_ slots that the MSVC objects reference;
// it resolves each API by name at initialization.  Only the three resolver
// entry points are needed here, and Winapi.Windows already declares them.
procedure OpenSSLInitImports(Gmh, Lla, Gpa: Pointer); cdecl; external name OSIPFX + 'OpenSSLInitImports';

procedure InitWin32Imports;
begin
  OpenSSLInitImports(@GetModuleHandleA, @LoadLibraryA, @GetProcAddress);
end;

var
  GInitialized: Boolean = False;

procedure OpenSSLInit;
begin
  if GInitialized then Exit;
  
  InitWin32Imports;
  OPENSSL_init_crypto(OPENSSL_INIT_LOAD_CRYPTO_STRINGS or OPENSSL_INIT_ADD_ALL_CIPHERS or OPENSSL_INIT_ADD_ALL_DIGESTS or OPENSSL_INIT_NO_LOAD_CONFIG, nil);
  GInitialized := True;
end;

function EVP_DigestBuf(const Data; Count: NativeUInt; const AlgName: AnsiString; out Digest: TBytes): Boolean;
var
  Md: PEVP_MD;
  Ctx: PEVP_MD_CTX;
  Size: Cardinal;
begin
  Result := False;
  Digest := nil;
  OpenSSLInit;
  Md := EVP_get_digestbyname(PAnsiChar(AlgName));
  if Md = nil then Exit;
  Ctx := EVP_MD_CTX_new;
  if Ctx = nil then Exit;
  try
    if EVP_DigestInit_ex(Ctx, Md, nil) <> 1 then Exit;
    if EVP_DigestUpdate(Ctx, @Data, Count) <> 1 then Exit;
    SetLength(Digest, EVP_MD_get_size(Md));
    if EVP_DigestFinal_ex(Ctx, PByte(Digest), Size) <> 1 then
    begin
      Digest := nil;
      Exit;
    end;
	
    SetLength(Digest, Size);
    Result := True;
  finally
    EVP_MD_CTX_free(Ctx);
  end;
end;

function OpenSSLLastError: string;
var
  E: LongWord;
  Buf: array[0..255] of AnsiChar;
begin
  E := ERR_get_error;
  if E = 0 then Exit('');
  FillChar(Buf, SizeOf(Buf), 0);
  ERR_error_string_n(E, Buf, SizeOf(Buf));
  Result := string(AnsiString(PAnsiChar(@Buf)));
end;

initialization
  OpenSSLInit;

end.
