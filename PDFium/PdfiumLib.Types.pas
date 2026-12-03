unit PdfiumLib.Types;

interface

const
  /// SDK 接口版本，必须与 DLL 的 PDFIUM_SDK_VERSION 一致
  PDFIUM_SDK_VERSION = 10000;

  /// DLL 文件名（x86/x64 同名，按进程位数自动选择）
  PDFIUM_DLL_NAME = 'pdfium.dll';

  // ---------------------------------------------------------------------------
  // 错误码
  // ---------------------------------------------------------------------------
const
  PDFERR_SUCCESS = 0;
  PDFERR_UNKNOWN = 1;
  PDFERR_FILE    = 2;
  /// < 文件不存在或无法打开
  PDFERR_FORMAT = 3;
  /// < 不是 PDF 或已损坏
  PDFERR_PASSWORD = 4;
  /// < 需要密码或密码错误
  PDFERR_SECURITY = 5;
  /// < 文档安全策略不支持
  PDFERR_PAGE = 6;
  /// < 页码越界或页面加载失败
  PDFERR_INVALID_ARGUMENT = 7;
  PDFERR_NOT_SUPPORTED    = 8;
  PDFERR_OUT_OF_MEMORY    = 9;

  // ---------------------------------------------------------------------------
  // 位图格式（与 FPDFBitmap_* 一致）
  // ---------------------------------------------------------------------------
const
  PBF_GRAY = 1;
  /// < 1 字节/像素
  PBF_BGR = 2;
  /// < 3 字节/像素
  PBF_BGRX = 3;
  /// < 4 字节/像素，忽略 Alpha
  PBF_BGRA = 4;
  /// < 4 字节/像素，BGRA，推荐配合 TBitmap(pf32bit) 使用

  // ---------------------------------------------------------------------------
  // 渲染标志（可 or 组合）
  // ---------------------------------------------------------------------------
const
  PRF_ANNOT = $0001;
  /// < 渲染注解
  PRF_LCD_TEXT = $0002;
  /// < LCD 子像素抗锯齿
  PRF_NO_NATIVE_TEXT         = $0004;
  PRF_GRAYSCALE              = $0008;
  PRF_REVERSE_BYTE_ORDER     = $0010;
  PRF_CONVERT_FILL_TO_STROKE = $0020;
  PRF_LIMITED_IMAGE_CACHE    = $0200;
  PRF_FORCE_HALFTONE         = $0400;
  PRF_NO_SMOOTH_TEXT         = $1000;
  PRF_NO_SMOOTH_IMAGE        = $2000;
  PRF_NO_SMOOTH_PATH         = $4000;

  // ---------------------------------------------------------------------------
  // 页面显示模式
  // ---------------------------------------------------------------------------
const
  PPM_UNKNOWN              = 0;
  PPM_USE_NONE             = 1;
  PPM_USE_OUTLINES         = 2;
  PPM_USE_THUMBS           = 3;
  PPM_FULL_SCREEN          = 4;
  PPM_USE_OPTIONAL_CONTENT = 5;
  PPM_USE_ATTACHMENTS      = 6;

  // ---------------------------------------------------------------------------
  // 表单字段类型
  // ---------------------------------------------------------------------------
const
  PFFT_UNKNOWN     = 0;
  PFFT_PUSHBUTTON  = 1;
  PFFT_CHECKBOX    = 2;
  PFFT_RADIOBUTTON = 3;
  PFFT_COMBOBOX    = 4;
  PFFT_LISTBOX     = 5;
  PFFT_TEXTFIELD   = 6;
  PFFT_SIGNATURE   = 7;

  // ---------------------------------------------------------------------------
  // 文本查找标志（可 or 组合）
  // ---------------------------------------------------------------------------
const
  PFF_MATCH_CASE       = $01;
  PFF_MATCH_WHOLE_WORD = $02;
  PFF_CONSECUTIVE      = $04;

  // ---------------------------------------------------------------------------
  // 记录结构（与 C++ 侧 4 字节对齐布局一一对应，不可随意增删字段）
  // ---------------------------------------------------------------------------
type
  TPdfRectF = record
    Left: Single;
    Top: Single;
    Right: Single;
    Bottom: Single;
  end;

  TPdfSizeF = record
    Width: Single;
    Height: Single;
  end;

  TPdfBookmarkInfo = record
    PageIndex: Integer;
    /// < 目标页码（从 0 开始），-1 表示无有效目标
    Level: Integer;
    // < 层级，根为 0
  end;

  TPdfFormFieldInfo = record
    FieldType: Integer;
    // < PFFT_*
    Flags: Integer;
    PageIndex: Integer;
    // < 所在页码，-1 表示未定位
    Reserved: Integer;
    Rect: TPdfRectF;
    // < 页面坐标下的矩形
  end;

  // 日志回调：ALevel 0=信息 1=警告 2=错误
  TPdfLogProc = procedure(AUser: Pointer; ALevel: Integer; AMessage: PAnsiChar); stdcall;

  // 自定义数据源回调：把 AOffset 处 ASize 字节读入 ABuffer，成功返回非 0
  TPdfReadBlockProc = function(AUser: Pointer; AOffset: UInt64; ABuffer: Pointer; ASize: Cardinal): Integer; stdcall;

  PPdfRectF         = ^TPdfRectF;
  PPdfSizeF         = ^TPdfSizeF;
  PPdfBookmarkInfo  = ^TPdfBookmarkInfo;
  PPdfFormFieldInfo = ^TPdfFormFieldInfo;

implementation

end.
