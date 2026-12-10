unit LibCSS;
(* NetSurf LibCSS 的 Delphi 静态链接绑定 *)

interface

{$IFDEF WIN64}
  {$L 'libcss_x64.obj'}
{$ELSE}
  {$L 'libcss_x86.obj'}
{$ENDIF}

const
  // ---- 伪元素 --------------------------------------------------------------
  //  css_select_results 的 styles 数组长度依赖它, 故这几个常量必须写在 type 之前。
  CSS_PSEUDO_ELEMENT_NONE         = 0;
  CSS_PSEUDO_ELEMENT_FIRST_LINE   = 1;
  CSS_PSEUDO_ELEMENT_FIRST_LETTER = 2;
  CSS_PSEUDO_ELEMENT_BEFORE       = 3;
  CSS_PSEUDO_ELEMENT_AFTER        = 4;
  CSS_PSEUDO_ELEMENT_COUNT        = 5;

type
  /// CSS 22.10 定点数
  css_fixed   = Integer;
  Pcss_fixed  = ^css_fixed;

  /// libcss 错误码
  css_error   = Integer;

  /// 计算值状态码 (各属性自己的枚举)
  css_code    = Integer;

  /// 颜色: 0xAARRGGBB
  css_color   = LongWord;
  Pcss_color  = ^css_color;

  /// 长度单位 (css_unit 枚举)
  css_unit    = Integer;
  Pcss_unit   = ^css_unit;

  /// CSS 语言级别 (css_language_level 枚举)
  css_language_level = Integer;

  /// lwc 字符串 (不透明)
  lwc_string  = Pointer;
  Plwc_string = ^lwc_string;

  /// 不透明句柄
  css_stylesheet      = Pointer;
  css_select_ctx      = Pointer;
  css_select_results  = Pointer;
  css_computed_style  = Pointer;
  css_hint            = Pointer;
  Pcss_hint           = ^css_hint;

  /// 限定名: 命名空间 + 本地名 (顺序与 css_qname 一致)
  css_qname = record
    ns_uri: lwc_string;   // 命名空间 URI, nil 表示无命名空间
    name:   lwc_string;
  end;
  PcssQname = ^css_qname;

  // ---- 运行时桥: 内存分配 --------------------------------------------------
  TdpMemAlloc   = function(Size: NativeUInt): Pointer; cdecl;
  TdpMemRealloc = function(Ptr: Pointer; Size: NativeUInt): Pointer; cdecl;
  TdpMemFree    = procedure(Ptr: Pointer); cdecl;

  dp_rt_api = record
    mem_alloc:   TdpMemAlloc;
    mem_realloc: TdpMemRealloc;
    mem_free:    TdpMemFree;
  end;
  Pdp_rt_api = ^dp_rt_api;

  // ---- 客户端回调 ----------------------------------------------------------
  TcssUrlResolutionFn = function(pw: Pointer; base: PAnsiChar; rel: lwc_string; abs_: Plwc_string): css_error; cdecl;

  // ---- 选择处理器 (顺序必须与 css_select_handler 完全一致) -----------------
  TNodeNameFn               = function(pw, node: Pointer; qname: PcssQname): css_error; cdecl;
  TNodeClassesFn            = function(pw, node: Pointer; classes: Pointer; n_classes: PLongWord): css_error; cdecl;
  TNodeIdFn                 = function(pw, node: Pointer; id: Plwc_string): css_error; cdecl;
  TNamedNodeFn              = function(pw, node: Pointer; const qname: PcssQname; found: PPointer): css_error; cdecl;
  TPairNodeFn               = function(pw, node: Pointer; found: PPointer): css_error; cdecl;
  TNodeHasNameFn            = function(pw, node: Pointer; const qname: PcssQname; match: PBoolean): css_error; cdecl;
  TNodeHasStrFn             = function(pw, node: Pointer; name: lwc_string; match: PBoolean): css_error; cdecl;
  TNodeHasAttrFn            = function(pw, node: Pointer; const qname: PcssQname; value: lwc_string; match: PBoolean): css_error; cdecl;
  TNodeMatchFn              = function(pw, node: Pointer; match: PBoolean): css_error; cdecl;
  TNodeCountSiblingsFn      = function(pw, node: Pointer; same_name, after: Boolean; count: PLongInt): css_error; cdecl;
  TNodeIsLangFn             = function(pw, node: Pointer; lang: lwc_string; match: PBoolean): css_error; cdecl;
  TNodePresentationalHintFn = function(pw, node: Pointer; n_hints: PLongWord; hints: Pcss_hint): css_error; cdecl;
  TUaDefaultFn              = function(pw: Pointer; property_: LongWord; hint: css_hint): css_error; cdecl;
  TSetNodeDataFn            = function(pw, node, data: Pointer): css_error; cdecl;
  TGetNodeDataFn            = function(pw, node: Pointer; data: PPointer): css_error; cdecl;

  // ---- 结构体 --------------------------------------------------------------
  css_stylesheet_params = record
    params_version: LongWord;
    level:          css_language_level;
    charset:        PAnsiChar;
    url:            PAnsiChar;
    title:          PAnsiChar;
    allow_quirks:   Boolean;
    inline_style:   Boolean;
    resolve:        TcssUrlResolutionFn;
    resolve_pw:     Pointer;
    import:         Pointer;
    import_pw:      Pointer;
    color:          Pointer;
    color_pw:       Pointer;
    font:           Pointer;
    font_pw:        Pointer;
  end;
  Pcss_stylesheet_params = ^css_stylesheet_params;

  css_media = record
    media_type:           LongWord;
    width:                css_fixed;
    height:               css_fixed;
    aspect_ratio:         css_fixed;
    orientation:          LongWord;
    resolution:           LongWord;
    scan:                 LongWord;
    grid:                 css_fixed;
    update_:              LongWord;
    overflow_block:       LongWord;
    overflow_inline:      LongWord;
    color:                css_fixed;
    color_index:          css_fixed;
    monochrome:           css_fixed;
    inverted_colors:      css_fixed;
    prefers_color_scheme: lwc_string;
    pointer_:             LongWord;
    any_pointer:          LongWord;
    hover:                LongWord;
    any_hover:            LongWord;
    light_level:          LongWord;
    scripting:            LongWord;
  end;
  Pcss_media = ^css_media;

  css_unit_ctx = record
    viewport_width:    css_fixed;
    viewport_height:   css_fixed;
    font_size_default: css_fixed;
    font_size_minimum: css_fixed;
    device_dpi:        css_fixed;
    root_style:        css_computed_style;
    pw:                Pointer;
    measure:           Pointer;
  end;
  Pcss_unit_ctx = ^css_unit_ctx;

  css_select_handler_rec = record
    handler_version:              LongWord;
    node_name:                    TNodeNameFn;
    node_classes:                 TNodeClassesFn;
    node_id:                      TNodeIdFn;
    named_ancestor_node:          TNamedNodeFn;
    named_parent_node:            TNamedNodeFn;
    named_sibling_node:           TNamedNodeFn;
    named_generic_sibling_node:   TNamedNodeFn;
    parent_node:                  TPairNodeFn;
    sibling_node:                 TPairNodeFn;
    node_has_name:                TNodeHasNameFn;
    node_has_class:               TNodeHasStrFn;
    node_has_id:                  TNodeHasStrFn;
    node_has_attribute:           TNodeHasAttrFn;
    node_has_attribute_equal:     TNodeHasAttrFn;
    node_has_attribute_dashmatch: TNodeHasAttrFn;
    node_has_attribute_includes:  TNodeHasAttrFn;
    node_has_attribute_prefix:    TNodeHasAttrFn;
    node_has_attribute_suffix:    TNodeHasAttrFn;
    node_has_attribute_substring: TNodeHasAttrFn;
    node_is_root:                 TNodeMatchFn;
    node_count_siblings:          TNodeCountSiblingsFn;
    node_is_empty:                TNodeMatchFn;
    node_is_link:                 TNodeMatchFn;
    node_is_visited:              TNodeMatchFn;
    node_is_hover:                TNodeMatchFn;
    node_is_active:               TNodeMatchFn;
    node_is_focus:                TNodeMatchFn;
    node_is_enabled:              TNodeMatchFn;
    node_is_disabled:             TNodeMatchFn;
    node_is_checked:              TNodeMatchFn;
    node_is_target:               TNodeMatchFn;
    node_is_lang:                 TNodeIsLangFn;
    node_presentational_hint:     TNodePresentationalHintFn;
    ua_default_for_property:      TUaDefaultFn;
    set_libcss_node_data:         TSetNodeDataFn;
    get_libcss_node_data:         TGetNodeDataFn;
  end;
  Pcss_select_handler_rec = ^css_select_handler_rec;

  css_select_results_rec = record
    styles: array [0 .. CSS_PSEUDO_ELEMENT_COUNT - 1] of css_computed_style;
  end;
  Pcss_select_results_rec = ^css_select_results_rec;

const
  // ---- 错误码 --------------------------------------------------------------
  CSS_OK               = 0;
  CSS_NOMEM            = 1;
  CSS_BADPARM          = 2;
  CSS_INVALID          = 3;
  CSS_FILENOTFOUND     = 4;
  CSS_NEEDDATA         = 5;
  CSS_BADCHARSET       = 6;
  CSS_EOF              = 7;
  CSS_IMPORTS_PENDING  = 8;
  CSS_PROPERTY_NOT_SET = 9;

  // ---- 语言级别 / 来源 / 媒体类型 ------------------------------------------
  CSS_LEVEL_21         = 2;
  CSS_LEVEL_3          = 3;
  CSS_LEVEL_DEFAULT    = CSS_LEVEL_21;

  CSS_ORIGIN_UA        = 0;
  CSS_ORIGIN_USER      = 1;
  CSS_ORIGIN_AUTHOR    = 2;

  CSS_MEDIA_AURAL      = 1 shl 0;
  CSS_MEDIA_BRAILLE    = 1 shl 1;
  CSS_MEDIA_EMBOSSED   = 1 shl 2;
  CSS_MEDIA_HANDHELD   = 1 shl 3;
  CSS_MEDIA_PRINT      = 1 shl 4;
  CSS_MEDIA_PROJECTION = 1 shl 5;
  CSS_MEDIA_SCREEN     = 1 shl 6;
  CSS_MEDIA_SPEECH     = 1 shl 7;
  CSS_MEDIA_TTY        = 1 shl 8;
  CSS_MEDIA_TV         = 1 shl 9;

  // ---- 伪元素 (定义在 type 之前, 见文件开头的 const 段) ---------------------

  // ---- ABI 版本 ------------------------------------------------------------
  CSS_STYLESHEET_PARAMS_VERSION_1 = 1;
  CSS_SELECT_HANDLER_VERSION_1    = 1;

  /// 22.10 定点数的小数位数
  CSS_RADIX_POINT = 10;

  /// 单位: CSS_UNIT_PX = 5 (css_unit 枚举)
  CSS_UNIT_PX = 5;

// ---- 运行时桥 -------------------------------------------------------------
function dp_install_runtime(api: Pdp_rt_api): Integer; cdecl; external;
function dp_runtime_ready: Integer; cdecl; external;
/// 注册 Delphi 内存管理器; 返回 0 表示成功。单元初始化时会自动调用一次。
function InstallLibCSSRuntime: Integer;

// ---- C 侧 shim (依赖 libcss 枚举值的逻辑放在 C 里, 见 dp_shim.c) ----------
function dp_ua_default_hint(property_: LongWord; hint: css_hint): css_error; cdecl; external;
function dp_lwc_isequal_ascii(a, b: lwc_string; match: PBoolean): css_error; cdecl; external;

// ---- libwapcaplet ---------------------------------------------------------
function lwc_intern_string(str: PAnsiChar; len: NativeUInt; out res: lwc_string): Integer; cdecl; external;
function dp_lwc_string_ref(str: lwc_string): lwc_string; cdecl; external;
procedure dp_lwc_string_unref(str: lwc_string); cdecl; external;
function dp_lwc_string_data(str: lwc_string): PAnsiChar; cdecl; external;
function dp_lwc_string_length(str: lwc_string): NativeUInt; cdecl; external;

// 与 C 侧同名的便利包装 (实现只是转发到上面的 shim)
function lwc_string_ref(str: lwc_string): lwc_string;
procedure lwc_string_unref(str: lwc_string);
function lwc_string_data(str: lwc_string): PAnsiChar;
function lwc_string_length(str: lwc_string): NativeUInt;

// ---- 样式表 ---------------------------------------------------------------
function css_error_to_string(ErrorCode: css_error): PAnsiChar; cdecl; external;
function css_stylesheet_create(const params: css_stylesheet_params; out sheet: css_stylesheet): css_error; cdecl; external;
function css_stylesheet_destroy(sheet: css_stylesheet): css_error; cdecl; external;
function css_stylesheet_append_data(sheet: css_stylesheet; data: PByte; len: NativeUInt): css_error; cdecl; external;
function css_stylesheet_data_done(sheet: css_stylesheet): css_error; cdecl; external;

// ---- 选择 -----------------------------------------------------------------
function css_select_ctx_create(out ctx: css_select_ctx): css_error; cdecl; external;
function css_select_ctx_destroy(ctx: css_select_ctx): css_error; cdecl; external;
function css_select_ctx_append_sheet(ctx: css_select_ctx; sheet: css_stylesheet; origin: LongWord; media: Pcss_media): css_error; cdecl; external;
// 注意: 第 7 个参数是 pw(原样传给 handler 回调), 不是伪元素下标 ——
// libcss 一次就把 styles[0..CSS_PSEUDO_ELEMENT_COUNT-1] 全部算好,
// 取哪一个用 StylesOf() 选择。
function css_select_style(ctx: css_select_ctx; node: Pointer; const unit_ctx: css_unit_ctx; const media: css_media; inline_style: Pointer; const handler: css_select_handler_rec; pw: Pointer; out result: css_select_results): css_error; cdecl; external;
function css_select_results_destroy(result: css_select_results): css_error; cdecl; external;

// ---- 计算值 (常用子集) ----------------------------------------------------
function css_computed_color(style: css_computed_style; out color: css_color): css_code; cdecl; external;
function css_computed_background_color(style: css_computed_style; out color: css_color): css_code; cdecl; external;
function css_computed_font_size(style: css_computed_style; out length: css_fixed; out unit_: css_unit): css_code; cdecl; external;
function css_computed_font_weight(style: css_computed_style): css_code; cdecl; external;
function css_computed_width(style: css_computed_style; out length: css_fixed; out unit_: css_unit): css_code; cdecl; external;
function css_computed_height(style: css_computed_style; out length: css_fixed; out unit_: css_unit): css_code; cdecl; external;
function css_computed_line_height(style: css_computed_style; out length: css_fixed; out unit_: css_unit): css_code; cdecl; external;
function css_computed_display(style: css_computed_style; root: Boolean): css_code; cdecl; external;

// ---- 便利函数 -------------------------------------------------------------
function CSSFixedToDouble(Value: css_fixed): Double;
function CSSColorToDelphi(Color: css_color): LongWord;
function StylesOf(Result_: css_select_results; PseudoElement: LongWord = CSS_PSEUDO_ELEMENT_NONE): css_computed_style;

implementation

var
  GApi: dp_rt_api;

function _mem_alloc(Size: NativeUInt): Pointer; cdecl;
begin
  try
    GetMem(Result, Size);
  except
    Result := nil;
  end;
end;

function _mem_realloc(Ptr: Pointer; Size: NativeUInt): Pointer; cdecl;
begin
  try
    ReallocMem(Ptr, Size);
    Result := Ptr;
  except
    Result := nil;
  end;
end;

procedure _mem_free(Ptr: Pointer); cdecl;
begin
  if Ptr <> nil then
    FreeMem(Ptr);
end;

function lwc_string_ref(str: lwc_string): lwc_string;
begin
  Result := dp_lwc_string_ref(str);
end;

procedure lwc_string_unref(str: lwc_string);
begin
  dp_lwc_string_unref(str);
end;

function lwc_string_data(str: lwc_string): PAnsiChar;
begin
  Result := dp_lwc_string_data(str);
end;

function lwc_string_length(str: lwc_string): NativeUInt;
begin
  Result := dp_lwc_string_length(str);
end;

function InstallLibCSSRuntime: Integer;
begin
  GApi.mem_alloc   := @_mem_alloc;
  GApi.mem_realloc := @_mem_realloc;
  GApi.mem_free    := @_mem_free;
  Result := dp_install_runtime(@GApi);
end;

function CSSFixedToDouble(Value: css_fixed): Double;
begin
  Result := Value / (1 shl CSS_RADIX_POINT);
end;

function CSSColorToDelphi(Color: css_color): LongWord;
begin
  // libcss 是 0xAARRGGBB, Delphi 的 TColor 是 0x00BBGGRR
  Result := ((Color and $00FF0000) shr 16) or (Color and $0000FF00) or ((Color and $000000FF) shl 16);
end;

function StylesOf(Result_: css_select_results; PseudoElement: LongWord): css_computed_style;
begin
  if Result_ = nil then
    Result := nil
  else
    Result := Pcss_select_results_rec(Result_).styles[PseudoElement];
end;

initialization
  InstallLibCSSRuntime;

end.
