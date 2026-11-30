//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//------------------------------------------------------------------------------
//  单元: cv4d.pas
//  说明: 所有接口类（纯虚方法，与 C++ 侧 vtable 一一对应）与 C 导出函数声明。
//        常量与结构体在 cvtype.pas 中。
//
//  重要约定
//   * 所有类都是 "纯接口类"：只用来承接 C++ 返回的对象指针，
//     绝对不要用 Delphi 的 Free/Destroy 释放，也不要在 Delphi 里继承它们；
//     必须调用对应的 DestroyXxx() 释放。
//   * 所有函数都是 cdecl 调用约定（Win64 下与 C++ 默认一致）。
//   * 出错时函数返回 0 / False / nil，可用 cv4d_GetLastError 取错误描述。
//==============================================================================
unit cv4d;

{$IFDEF FPC}
  {$MODE DELPHI}
{$ENDIF}
{$A8}
{$MINENUMSIZE 4}
{$Z4}
{$WARN SYMBOL_PLATFORM OFF}

interface

uses
  {$IFDEF MSWINDOWS}Winapi.Windows,{$ENDIF}
  System.SysUtils,
  cvtype;

const
  /// DLL 名称。发布时把 cv4d.dll 与 OpenCV 的 opencv_*.dll 放在 exe 同目录即可。
  c_strOpenCV4DelphiDllName = 'cv4d.dll';

type
  //==========================================================================
  // 前向声明
  //==========================================================================
  OcvMat            = class;
  OcvIntVector      = class;
  OcvFloatVector    = class;
  OcvDoubleVector   = class;
  OcvByteVector     = class;
  OcvPointVector    = class;
  OcvPoint2fVector  = class;
  OcvRectVector     = class;
  OcvKeyPointVector = class;
  OcvDMatchVector   = class;
  OcvMatVector      = class;
  OcvContours       = class;
  OcvStringVector   = class;

  POcvMat = ^OcvMat;

  //==========================================================================
  // OcvMat：cv::Mat 的纯虚接口
  //   虚方法顺序必须与 C++ 侧 OcvMat 完全一致
  //==========================================================================
  OcvMat = class
  public
    // ---- 基本信息 ----
    function  GetWidth: Integer; virtual; cdecl; abstract;
    function  GetHeight: Integer; virtual; cdecl; abstract;
    function  GetChannels: Integer; virtual; cdecl; abstract;
    function  GetDepth: Integer; virtual; cdecl; abstract;
    function  IsEmpty: Boolean; virtual; cdecl; abstract;
    function  GetData: PByte; virtual; cdecl; abstract;
    function  GetTotalBytes: NativeUInt; virtual; cdecl; abstract;
    procedure Release; virtual; cdecl; abstract;
    function  GetType: Integer; virtual; cdecl; abstract;
    function  GetDims: Integer; virtual; cdecl; abstract;
    function  GetElemSize: Integer; virtual; cdecl; abstract;
    function  GetElemSize1: Integer; virtual; cdecl; abstract;
    function  GetStep: NativeUInt; virtual; cdecl; abstract;
    function  GetStep1: NativeUInt; virtual; cdecl; abstract;
    function  GetTotal: NativeUInt; virtual; cdecl; abstract;
    function  IsContinuous: Boolean; virtual; cdecl; abstract;
    function  IsSubmatrix: Boolean; virtual; cdecl; abstract;
    function  GetRowData(row: Integer): PByte; virtual; cdecl; abstract;
    // ---- 创建 / 赋值 ----
    procedure Create(rows, cols, matType: Integer); virtual; cdecl; abstract;
    procedure CreateZeros(rows, cols, matType: Integer); virtual; cdecl; abstract;
    procedure CreateOnes(rows, cols, matType: Integer); virtual; cdecl; abstract;
    procedure CreateEye(rows, cols, matType: Integer); virtual; cdecl; abstract;
    procedure CloneTo(dst: OcvMat); virtual; cdecl; abstract;
    procedure CopyTo(dst: OcvMat); virtual; cdecl; abstract;
    procedure CopyToMask(dst, mask: OcvMat); virtual; cdecl; abstract;
    procedure Assign(src: OcvMat); virtual; cdecl; abstract;
    procedure ConvertTo(dst: OcvMat; rtype: Integer; alpha, beta: Double); virtual; cdecl; abstract;
    procedure SetTo(v0, v1, v2, v3: Double; mask: OcvMat); virtual; cdecl; abstract;
    procedure SetIdentity(value: Double); virtual; cdecl; abstract;
    // ---- 区域 / 形状 ----
    procedure RowTo(row: Integer; dst: OcvMat); virtual; cdecl; abstract;
    procedure ColTo(col: Integer; dst: OcvMat); virtual; cdecl; abstract;
    procedure RowRangeTo(start, stop: Integer; dst: OcvMat); virtual; cdecl; abstract;
    procedure ColRangeTo(start, stop: Integer; dst: OcvMat); virtual; cdecl; abstract;
    procedure RoiTo(x, y, w, h: Integer; dst: OcvMat); virtual; cdecl; abstract;
    procedure AdjustROI(top, bottom, left, right: Integer); virtual; cdecl; abstract;
    procedure ReshapeTo(cn, rows: Integer; dst: OcvMat); virtual; cdecl; abstract;
    procedure DiagTo(d: Integer; dst: OcvMat); virtual; cdecl; abstract;
    procedure TransposeTo(dst: OcvMat); virtual; cdecl; abstract;
    // ---- 元素访问 ----
    function  GetU8(row, col, cn: Integer): Byte; virtual; cdecl; abstract;
    procedure SetU8(row, col, cn: Integer; v: Byte); virtual; cdecl; abstract;
    function  GetF32(row, col, cn: Integer): Single; virtual; cdecl; abstract;
    procedure SetF32(row, col, cn: Integer; v: Single); virtual; cdecl; abstract;
    function  GetF64(row, col, cn: Integer): Double; virtual; cdecl; abstract;
    procedure SetF64(row, col, cn: Integer; v: Double); virtual; cdecl; abstract;
    function  GetI32(row, col, cn: Integer): Integer; virtual; cdecl; abstract;
    procedure SetI32(row, col, cn: Integer; v: Integer); virtual; cdecl; abstract;
    ///  N 维形状查询：dims>2（如 dnn blob）时 GetWidth/GetHeight 返回 -1，请用本函数
    function  GetDimSize(dim: Integer): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvCore：core 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvCore 完全一致
  //==========================================================================
  OcvCore = class
  public
    // ---- 逐元素算术 ----
    procedure Add(a, b, dst, mask: OcvMat; dtype: Integer); virtual; cdecl; abstract;
    procedure AddScalar(a: OcvMat; v0, v1, v2, v3: Double; dst, mask: OcvMat; dtype: Integer); virtual; cdecl; abstract;
    procedure Subtract(a, b, dst, mask: OcvMat; dtype: Integer); virtual; cdecl; abstract;
    procedure SubtractScalar(a: OcvMat; v0, v1, v2, v3: Double; dst, mask: OcvMat; dtype: Integer); virtual; cdecl; abstract;
    procedure Multiply(a, b, dst: OcvMat; scale: Double; dtype: Integer); virtual; cdecl; abstract;
    procedure Divide(a, b, dst: OcvMat; scale: Double; dtype: Integer); virtual; cdecl; abstract;
    procedure DivideScalar(v: Double; a, dst: OcvMat; dtype: Integer); virtual; cdecl; abstract;
    procedure Absdiff(a, b, dst: OcvMat); virtual; cdecl; abstract;
    procedure AbsdiffScalar(a: OcvMat; v0, v1, v2, v3: Double; dst: OcvMat); virtual; cdecl; abstract;
    procedure AddWeighted(a: OcvMat; alpha: Double; b: OcvMat; beta, gamma: Double; dst: OcvMat; dtype: Integer); virtual; cdecl; abstract;
    procedure ScaleAdd(a: OcvMat; alpha: Double; b, dst: OcvMat); virtual; cdecl; abstract;
    procedure Sqrt(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure Pow(src: OcvMat; power: Double; dst: OcvMat); virtual; cdecl; abstract;
    procedure Exp(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure Log(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure ConvertScaleAbs(src, dst: OcvMat; alpha, beta: Double); virtual; cdecl; abstract;
    procedure Normalize(src, dst: OcvMat; alpha, beta: Double; normType, dtype: Integer; mask: OcvMat); virtual; cdecl; abstract;
    // ---- 位运算 / 比较 ----
    procedure BitwiseAnd(a, b, dst, mask: OcvMat); virtual; cdecl; abstract;
    procedure BitwiseOr(a, b, dst, mask: OcvMat); virtual; cdecl; abstract;
    procedure BitwiseXor(a, b, dst, mask: OcvMat); virtual; cdecl; abstract;
    procedure BitwiseNot(src, dst, mask: OcvMat); virtual; cdecl; abstract;
    procedure Compare(a, b, dst: OcvMat; cmpOp: Integer); virtual; cdecl; abstract;
    procedure CompareScalar(a: OcvMat; v0, v1, v2, v3: Double; dst: OcvMat; cmpOp: Integer); virtual; cdecl; abstract;
    procedure InRange(src: OcvMat; lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3: Double; dst: OcvMat); virtual; cdecl; abstract;
    procedure Max(a, b, dst: OcvMat); virtual; cdecl; abstract;
    procedure Min(a, b, dst: OcvMat); virtual; cdecl; abstract;
    procedure LUT(src, lut, dst: OcvMat); virtual; cdecl; abstract;
    // ---- 统计 ----
    function  Sum(src: OcvMat; sout: POcvScalar): Double; virtual; cdecl; abstract;
    procedure Mean(src, mask: OcvMat; sout: POcvScalar); virtual; cdecl; abstract;
    procedure MeanStdDev(src, mask: OcvMat; meanOut, stddevOut: POcvScalar); virtual; cdecl; abstract;
    procedure MinMaxLoc(src, mask: OcvMat; minVal, maxVal: PDouble; minLoc, maxLoc: POcvPoint); virtual; cdecl; abstract;
    function  CountNonZero(src: OcvMat): Integer; virtual; cdecl; abstract;
    function  Norm(src: OcvMat; normType: Integer; mask: OcvMat): Double; virtual; cdecl; abstract;
    function  NormDiff(a, b: OcvMat; normType: Integer; mask: OcvMat): Double; virtual; cdecl; abstract;
    function  FindNonZero(src: OcvMat; points: OcvPointVector): Integer; virtual; cdecl; abstract;
    // ---- 通道 / 拼接 / 变换 ----
    function  Split(src: OcvMat; mv: OcvMatVector): Integer; virtual; cdecl; abstract;
    procedure Merge(mv: OcvMatVector; dst: OcvMat); virtual; cdecl; abstract;
    procedure HConcat(a, b, dst: OcvMat); virtual; cdecl; abstract;
    procedure VConcat(a, b, dst: OcvMat); virtual; cdecl; abstract;
    procedure Flip(src, dst: OcvMat; flipCode: Integer); virtual; cdecl; abstract;
    procedure Rotate(src, dst: OcvMat; rotateCode: Integer); virtual; cdecl; abstract;
    procedure RepeatMat(src: OcvMat; ny, nx: Integer; dst: OcvMat); virtual; cdecl; abstract;
    procedure Transpose(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure Reduce(src, dst: OcvMat; dim, rtype, dtype: Integer); virtual; cdecl; abstract;
    procedure Sort(src, dst: OcvMat; flags: Integer); virtual; cdecl; abstract;
    procedure SortIdx(src, dst: OcvMat; flags: Integer); virtual; cdecl; abstract;
    // ---- 线性代数 ----
    procedure Mul(a, b, dst: OcvMat; scale: Double); virtual; cdecl; abstract;
    procedure Gemm(a, b: OcvMat; alpha: Double; c: OcvMat; beta: Double; dst: OcvMat; flags: Integer); virtual; cdecl; abstract;
    function  Invert(src, dst: OcvMat; method: Integer): Integer; virtual; cdecl; abstract;
    function  Solve(src1, src2, dst: OcvMat; flags: Integer): Integer; virtual; cdecl; abstract;
    function  Trace(src: OcvMat): Double; virtual; cdecl; abstract;
    function  Determinant(src: OcvMat): Double; virtual; cdecl; abstract;
    function  Dot(a, b: OcvMat): Double; virtual; cdecl; abstract;
    // ---- 极坐标 / 随机数 ----
    procedure Magnitude(x, y, dst: OcvMat); virtual; cdecl; abstract;
    procedure CartToPolar(x, y, mag, angle: OcvMat; angleInDegrees: Integer); virtual; cdecl; abstract;
    procedure PolarToCart(mag, angle, x, y: OcvMat; angleInDegrees: Integer); virtual; cdecl; abstract;
    procedure RandU(dst: OcvMat; lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3: Double); virtual; cdecl; abstract;
    procedure RandN(dst: OcvMat; mean0, mean1, mean2, mean3, std0, std1, std2, std3: Double); virtual; cdecl; abstract;
  end;

  //==========================================================================
  // 容器类：槽位 0-5 固定，派生类型在槽位 6 起追加 Add
  //==========================================================================
  OcvIntVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: PInteger; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: PInteger; count: Integer); virtual; cdecl; abstract;
    procedure Add(value: Integer); virtual; cdecl; abstract;
    /// 越界返回 0（槽位 7）
    function  GetAtValue(index: Integer): Integer; virtual; cdecl; abstract;
  end;

  OcvFloatVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: PSingle; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: PSingle; count: Integer); virtual; cdecl; abstract;
    procedure Add(value: Single); virtual; cdecl; abstract;
    function  GetAtValue(index: Integer): Double; virtual; cdecl; abstract;
  end;

  OcvDoubleVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: PDouble; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: PDouble; count: Integer); virtual; cdecl; abstract;
    procedure Add(value: Double); virtual; cdecl; abstract;
  end;

  OcvByteVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: PByte; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: PByte; count: Integer); virtual; cdecl; abstract;
    procedure Add(value: Byte); virtual; cdecl; abstract;
  end;

  OcvPointVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: POcvPoint; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: POcvPoint; count: Integer); virtual; cdecl; abstract;
    procedure Add(x, y: Integer); virtual; cdecl; abstract;
  end;

  OcvPoint2fVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: POcvPoint2f; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: POcvPoint2f; count: Integer); virtual; cdecl; abstract;
    procedure Add(x, y: Single); virtual; cdecl; abstract;
  end;

  OcvRectVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: POcvRect; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: POcvRect; count: Integer); virtual; cdecl; abstract;
    procedure Add(x, y, w, h: Integer); virtual; cdecl; abstract;
  end;

  OcvKeyPointVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: POcvKeyPoint; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: POcvKeyPoint; count: Integer); virtual; cdecl; abstract;
    procedure AddEx(x, y, ksize, angle, response: Single; octave, classId: Integer); virtual; cdecl; abstract;
  end;

  OcvDMatchVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: POcvDMatch; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: POcvDMatch; count: Integer); virtual; cdecl; abstract;
    procedure AddEx(queryIdx, trainIdx, imgIdx: Integer; distance: Single); virtual; cdecl; abstract;
  end;

  /// Mat 数组容器。
  /// 重要所有权约定：AddMat / AddPtr 之后，容器的 Destroy 会连带 delete 所有元素，
  /// 调用方**不要**再对同一批 OcvMat 调用 DestroyOcvMat（会 double free）。
  /// GetAt 只是把数据头共享给 dst，dst 仍需自己 Destroy。
  OcvMatVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: POcvMat; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: POcvMat; count: Integer); virtual; cdecl; abstract;
    procedure AddMat(m: OcvMat); virtual; cdecl; abstract;
    procedure GetAt(index: Integer; dst: OcvMat); virtual; cdecl; abstract;
  end;

  OcvContours = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetPointCount(index: Integer): Integer; virtual; cdecl; abstract;
    function  GetPoints(index: Integer): POcvPoint; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure Add; virtual; cdecl; abstract;
    procedure AddPoint(contourIndex, x, y: Integer); virtual; cdecl; abstract;
    procedure ReservePoints(contourIndex, n: Integer); virtual; cdecl; abstract;
  end;

  /// 字符串容器（层名、输出名等）
  ///   GetAt 返回容器内部指针，请在容器被修改前复制成 string
  OcvStringVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    /// 内部是 std::string*，Delphi 侧不要解引用，请用 GetAt
    function  GetData: Pointer; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: Pointer; count: Integer); virtual; cdecl; abstract;
    procedure AddStr(s: PAnsiChar); virtual; cdecl; abstract;
    function  GetAt(index: Integer): PAnsiChar; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvText：Text 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvText 完全一致
  //==========================================================================
  OcvText = class
  public
    function  ComputeNMChannels(src: OcvMat; channels: OcvMatVector; mode: Integer): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvShape：Shape 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvShape 完全一致
  //==========================================================================
  OcvShape = class
  public
    function  EMDL1(signature1, signature2: OcvMat): Single; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvLinemod：Linemod 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvLinemod 完全一致
  //==========================================================================
  /// LINE-MOD 特征点容器
  OcvFeatureVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: Pointer; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: Pointer; count: Integer); virtual; cdecl; abstract;
    procedure AddFeature(x, y, labelId: Integer); virtual; cdecl; abstract;
  end;

  /// LINE-MOD 模板容器
  OcvTemplateVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    /// features 可为 nil（添加无特征点的空模板）
    procedure AddTemplate(width, height, pyramidLevel: Integer;
                          features: OcvFeatureVector); virtual; cdecl; abstract;
    /// 取模板概要（宽高、金字塔层、特征点数量）
    procedure GetAt(index: Integer; var dst: TOcvLinemodTemplate); virtual; cdecl; abstract;
    procedure GetFeature(templateIndex, featureIndex: Integer;
                         var dst: TOcvLinemodFeature); virtual; cdecl; abstract;
  end;
  OcvLinemod = class
  public
    procedure Colormap(quantized, dst: OcvMat); virtual; cdecl; abstract;
    procedure DrawFeatures(img: OcvMat; templates: OcvTemplateVector; x, y, size: Integer); virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvOptFlow：OptFlow 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvOptFlow 完全一致
  //==========================================================================
  OcvOptFlow = class
  public
    procedure CalcOpticalFlowSFFull(from, aTo, flow: OcvMat; layers, averagingBlockSize, maxFlow: Integer; sigmaDist, sigmaColor: Double; postprocessWindow: Integer; sigmaDistFix, sigmaColorFix, occThr: Double; upscaleAveragingRadius: Integer; upscaleSigmaDist, upscaleSigmaColor, speedUpThr: Double); virtual; cdecl; abstract;
    procedure CalcOpticalFlowSF(from, aTo, flow: OcvMat; layers, averagingBlockSize, maxFlow: Integer); virtual; cdecl; abstract;
    procedure CalcOpticalFlowSparseToDense(from, aTo, flow: OcvMat; gridStep, k: Integer; sigma: Single; usePostProc: Integer; fgsLambda, fgsSigma: Single); virtual; cdecl; abstract;
    function  ReadOpticalFlow(path: PAnsiChar): OcvMat; virtual; cdecl; abstract;
    function  WriteOpticalFlow(path: PAnsiChar; flow: OcvMat): Integer; virtual; cdecl; abstract;
    procedure UpdateMotionHistory(silhouette, mhi: OcvMat; timestamp, duration: Double); virtual; cdecl; abstract;
    procedure CalcMotionGradient(mhi, mask, orientation: OcvMat; delta1, delta2: Double; apertureSize: Integer); virtual; cdecl; abstract;
    function  CalcGlobalOrientation(orientation, mask, mhi: OcvMat; timestamp, duration: Double): Double; virtual; cdecl; abstract;
    function  SegmentMotion(mhi, segmask: OcvMat; boundingRects: OcvRectVector; timestamp, segThresh: Double): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvFeatures：Features 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvFeatures 完全一致
  //==========================================================================
  OcvFeatures = class
  public
    procedure DrawKeypoints(image: OcvMat; kps: OcvKeyPointVector; outImage: OcvMat; b, g, r, a: Double; flags: Integer); virtual; cdecl; abstract;
    procedure DrawMatches(img1: OcvMat; kps1: OcvKeyPointVector; img2: OcvMat; kps2: OcvKeyPointVector; matches: OcvDMatchVector; outImg: OcvMat; mb, mg, mr, ma, sb, sg, sr, sa: Double; flags: Integer); virtual; cdecl; abstract;
    function  FilterMatchesByDistance(matches: OcvDMatchVector; maxDistance: Double): Integer; virtual; cdecl; abstract;
    function  RatioTest(knnMatches: OcvDMatchVector; counts: OcvIntVector; ratio: Double; outMatches: OcvDMatchVector): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvXPhoto：Xphoto 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvXPhoto 完全一致
  //==========================================================================
  OcvXPhoto = class
  public
    procedure OilPainting(src, dst: OcvMat; size, dynRatio, code: Integer); virtual; cdecl; abstract;
    procedure OilPainting2(src, dst: OcvMat; size, dynRatio: Integer); virtual; cdecl; abstract;
    procedure ApplyChannelGains(src, dst: OcvMat; bGain, gGain, rGain: Double); virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvVideoIO：Videoio 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvVideoIO 完全一致
  //==========================================================================
  OcvVideoIO = class
  public
    function  FourCC(c1, c2, c3, c4: AnsiChar): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvVideo：Video 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvVideo 完全一致
  //==========================================================================
  OcvVideo = class
  public
    function  CalcOpticalFlowPyrLK(prevImg, nextImg: OcvMat; prevPts, nextPts: OcvPoint2fVector; status, err: OcvMat; winW, winH, maxLevel, maxCount: Integer; epsilon: Double; flags: Integer; minEigThreshold: Double): Integer; virtual; cdecl; abstract;
    procedure CalcOpticalFlowFarneback(prev, next, flow: OcvMat; pyrScale: Double; levels, winsize, iterations, polyN: Integer; polySigma: Double; flags: Integer); virtual; cdecl; abstract;
    function  CamShift(probImage: OcvMat; windowX, windowY, windowW, windowH: PInteger; maxCount: Integer; epsilon: Double; outRect: POcvRotatedRect): Integer; virtual; cdecl; abstract;
    function  MeanShift(probImage: OcvMat; windowX, windowY, windowW, windowH: PInteger; maxCount: Integer; epsilon: Double): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvObjDetect：ObjDetect 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvObjDetect 完全一致
  //==========================================================================
  OcvObjDetect = class
  public
    function  FindChessboardCorners(image: OcvMat; patternW, patternH: Integer; corners: OcvMat; flags: Integer): Integer; virtual; cdecl; abstract;
    procedure DrawChessboardCorners(image: OcvMat; patternW, patternH: Integer; corners: OcvMat; patternWasFound: Integer); virtual; cdecl; abstract;
    function  CheckChessboard(image: OcvMat; patternW, patternH: Integer): Integer; virtual; cdecl; abstract;
    function  Find4QuadCornerSubpix(image, corners: OcvMat; regionW, regionH: Integer): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvIntensity：Intensity 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvIntensity 完全一致
  //==========================================================================
  OcvIntensity = class
  public
    procedure LogTransform(input, output: OcvMat); virtual; cdecl; abstract;
    procedure GammaCorrection(input, output: OcvMat; gamma: Double); virtual; cdecl; abstract;
    procedure Autoscaling(input, output: OcvMat); virtual; cdecl; abstract;
    procedure ContrastStretching(input, output: OcvMat; r1, s1, r2, s2: Integer); virtual; cdecl; abstract;
    procedure BIMEF(input, output: OcvMat; mu, a, b: Double); virtual; cdecl; abstract;
    procedure BIMEF2(input, output: OcvMat; k, mu, a, b: Double); virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvDnn：Dnn 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvDnn 完全一致
  //==========================================================================
  OcvDnn = class
  public
    function  BlobFromImage(image: OcvMat; scalefactor: Double; width, height: Integer; mean: TOcvScalar; swapRB, crop, ddepth: Integer): OcvMat; virtual; cdecl; abstract;
    function  BlobFromImages(images: OcvMatVector; scalefactor: Double; width, height: Integer; mean: TOcvScalar; swapRB, crop, ddepth: Integer): OcvMat; virtual; cdecl; abstract;
    function  ImagesFromBlob(blob: OcvMat; images: OcvMatVector): Integer; virtual; cdecl; abstract;
    function  GetAvailableBackends(backends, targets: OcvIntVector): PAnsiChar; virtual; cdecl; abstract;
    procedure NMSBoxes(bboxes: OcvRectVector; scores: OcvFloatVector; scoreThreshold, nmsThreshold: Single; indices: OcvIntVector); virtual; cdecl; abstract;
    procedure NMSBoxesBatched(bboxes: OcvRectVector; scores: OcvFloatVector; classIds: OcvIntVector; scoreThreshold, nmsThreshold: Single; indices: OcvIntVector); virtual; cdecl; abstract;
    procedure SoftNMSBoxes(bboxes: OcvRectVector; scores: OcvFloatVector; scoreThreshold, nmsThreshold: Single; indices: OcvIntVector; topK: Integer; sigma: Single; method: Integer); virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvCalib3D：Calib 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvCalib3D 完全一致
  //==========================================================================
  OcvCalib3D = class
  public
    function  CalibrateCamera(objectPoints, imagePoints: OcvMatVector; imageW, imageH: Integer; cameraMatrix, distCoeffs: OcvMat; rvecs, tvecs: OcvMatVector; flags, maxCount: Integer; epsilon: Double): Double; virtual; cdecl; abstract;
    function  InitCameraMatrix2D(objectPoints, imagePoints: OcvMatVector; imageW, imageH: Integer; aspectRatio: Double; cameraMatrix: OcvMat): Integer; virtual; cdecl; abstract;
    procedure Undistort(src, dst, cameraMatrix, distCoeffs, newCameraMatrix: OcvMat); virtual; cdecl; abstract;
    procedure InitUndistortRectifyMap(cameraMatrix, distCoeffs, r, newCameraMatrix: OcvMat; sizeW, sizeH, m1type: Integer; map1, map2: OcvMat); virtual; cdecl; abstract;
    function  StereoCalibrate(objectPoints, imagePoints1, imagePoints2: OcvMatVector; cameraMatrix1, distCoeffs1, cameraMatrix2, distCoeffs2: OcvMat; imageW, imageH: Integer; r, t, e, f: OcvMat; flags, maxCount: Integer; epsilon: Double): Double; virtual; cdecl; abstract;
    procedure StereoRectify(cameraMatrix1, distCoeffs1, cameraMatrix2, distCoeffs2: OcvMat; imageW, imageH: Integer; r, t, r1, r2, p1, p2, q: OcvMat; flags: Integer; alpha: Double; newImageW, newImageH: Integer); virtual; cdecl; abstract;
    function  StereoRectifyUncalibrated(points1, points2, f: OcvMat; imageW, imageH: Integer; h1, h2: OcvMat; threshold: Double): Integer; virtual; cdecl; abstract;
    procedure ReprojectImageTo3D(disparity, dst3d, q: OcvMat; handleMissingValues, ddepth: Integer); virtual; cdecl; abstract;
    procedure FilterSpeckles(disparity: OcvMat; newVal: Double; maxDiff: Integer; maxSpeckleSize: Double); virtual; cdecl; abstract;
    function  FindHomography(srcPoints, dstPoints, outH: OcvMat; method: Integer; ransacReprojThreshold: Double; mask: OcvMat; maxIters: Integer; confidence: Double): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvImgCodecs：ImgCodecs 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvImgCodecs 完全一致
  //==========================================================================
  OcvImgCodecs = class
  public
    function  ImRead(filename: PAnsiChar; dst: OcvMat; flags: Integer): Integer; virtual; cdecl; abstract;
    function  ImWrite(filename: PAnsiChar; img: OcvMat): Integer; virtual; cdecl; abstract;
    function  ImWriteEx(filename: PAnsiChar; img: OcvMat; params: PInteger; paramCount: Integer): Integer; virtual; cdecl; abstract;
    function  ImDecode(buf: PByte; size: Integer; dst: OcvMat; flags: Integer): Integer; virtual; cdecl; abstract;
    function  ImEncode(ext: PAnsiChar; img: OcvMat; outBuf: PByte; outSize: PNativeUInt; params: PInteger; paramCount: Integer): Integer; virtual; cdecl; abstract;
    procedure FreeBuffer(p: Pointer); virtual; cdecl; abstract;
    function  ImReadMulti(filename: PAnsiChar; mats: OcvMatVector; flags: Integer): Integer; virtual; cdecl; abstract;
    function  ImCount(filename: PAnsiChar; flags: Integer): Integer; virtual; cdecl; abstract;
    function  HaveImageReader(filename: PAnsiChar): Integer; virtual; cdecl; abstract;
    function  HaveImageWriter(filename: PAnsiChar): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvHighGui：HighGui 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvHighGui 完全一致
  //==========================================================================
  OcvHighGui = class
  public
    procedure NamedWindow(winname: PAnsiChar; flags: Integer); virtual; cdecl; abstract;
    procedure DestroyWindow(winname: PAnsiChar); virtual; cdecl; abstract;
    procedure DestroyAllWindows; virtual; cdecl; abstract;
    procedure Imshow(winname: PAnsiChar; mat: OcvMat); virtual; cdecl; abstract;
    function  WaitKey(delay: Integer): Integer; virtual; cdecl; abstract;
    function  WaitKeyEx(delay: Integer): Integer; virtual; cdecl; abstract;
    function  PollKey: Integer; virtual; cdecl; abstract;
    procedure ResizeWindow(winname: PAnsiChar; width, height: Integer); virtual; cdecl; abstract;
    procedure MoveWindow(winname: PAnsiChar; x, y: Integer); virtual; cdecl; abstract;
    procedure SetWindowTitle(winname, title: PAnsiChar); virtual; cdecl; abstract;
    procedure SetWindowProperty(winname: PAnsiChar; propId: Integer; value: Double); virtual; cdecl; abstract;
    function  GetWindowProperty(winname: PAnsiChar; propId: Integer): Double; virtual; cdecl; abstract;
    function  GetWindowImageRect(winname: PAnsiChar; outRect: POcvRect): Integer; virtual; cdecl; abstract;
    function  CurrentUIFramework: PAnsiChar; virtual; cdecl; abstract;
    function  GetTrackbarPos(trackbarname, winname: PAnsiChar): Integer; virtual; cdecl; abstract;
    procedure SetTrackbarPos(trackbarname, winname: PAnsiChar; pos: Integer); virtual; cdecl; abstract;
    procedure SetTrackbarMax(trackbarname, winname: PAnsiChar; maxval: Integer); virtual; cdecl; abstract;
    function  SetMouseCallback(winname: PAnsiChar; cb, userdata: Pointer): Integer; virtual; cdecl; abstract;
    function  GetMouseWheelDelta(flags: Integer): Integer; virtual; cdecl; abstract;
    function  SelectROI(winname: PAnsiChar; img: OcvMat; showCrosshair, fromCenter: Integer; outRect: POcvRect): Integer; virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvXImgProc：XimgProc 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvXImgProc 完全一致
  //==========================================================================
  OcvXImgProc = class
  public
    procedure GuidedFilter(guide, src, dst: OcvMat; radius: Integer; eps: Double; dDepth: Integer; scale: Double); virtual; cdecl; abstract;
    procedure DtFilter(guide, src, dst: OcvMat; sigmaSpatial, sigmaColor: Double; mode, numIters: Integer); virtual; cdecl; abstract;
    procedure AmFilter(joint, src, dst: OcvMat; sigmaS, sigmaR: Double; adjustOutliers: Integer); virtual; cdecl; abstract;
    procedure JointBilateralFilter(joint, src, dst: OcvMat; d: Integer; sigmaColor, sigmaSpace: Double; borderType: Integer); virtual; cdecl; abstract;
    procedure BilateralTextureFilter(src, dst: OcvMat; fr, numIter: Integer; sigmaAlpha, sigmaAvg: Double); virtual; cdecl; abstract;
    procedure RollingGuidanceFilter(src, dst: OcvMat; d: Integer; sigmaColor, sigmaSpace: Double; numOfIter, borderType: Integer); virtual; cdecl; abstract;
    procedure FastGlobalSmootherFilter(guide, src, dst: OcvMat; lambda, sigmaColor, lambdaAttenuation: Double; numIter: Integer); virtual; cdecl; abstract;
    procedure L0Smooth(src, dst: OcvMat; lambda, kappa: Double); virtual; cdecl; abstract;
    procedure WeightedMedianFilter(joint, src, dst: OcvMat; r: Integer; sigma: Double; weightType: Integer; mask: OcvMat); virtual; cdecl; abstract;
    procedure EdgePreservingFilter(src, dst: OcvMat; d: Integer; threshold: Double); virtual; cdecl; abstract;
    procedure NiBlackThreshold(src, dst: OcvMat; maxValue: Double; aType, blockSize: Integer; k: Double; binarizationMethod: Integer; r: Double); virtual; cdecl; abstract;
    procedure Thinning(src, dst: OcvMat; thinningType: Integer); virtual; cdecl; abstract;
    procedure AnisotropicDiffusion(src, dst: OcvMat; alpha, K: Double; niters: Integer); virtual; cdecl; abstract;
    procedure CovarianceEstimation(src, dst: OcvMat; windowRows, windowCols: Integer); virtual; cdecl; abstract;
    procedure PeiLinNormalization(I, T: OcvMat); virtual; cdecl; abstract;
    function  FindEllipses(image, ellipses: OcvMat; scoreThreshold, reliabilityThreshold, centerDistanceThreshold: Double): Integer; virtual; cdecl; abstract;
    procedure FastHoughTransform(src, dst: OcvMat; dstMatDepth, angleRange, op, makeSkew: Integer); virtual; cdecl; abstract;
    procedure BrightEdges(original, edgeview: OcvMat; contrast, shortrange, longrange: Integer); virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvPhoto：Photo 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvPhoto 完全一致
  //==========================================================================
  OcvPhoto = class
  public
    procedure FastNlMeansDenoising(src, dst: OcvMat; h: Double; templateWindowSize, searchWindowSize: Integer); virtual; cdecl; abstract;
    procedure FastNlMeansDenoisingColored(src, dst: OcvMat; h, hColor: Double; templateWindowSize, searchWindowSize: Integer); virtual; cdecl; abstract;
    procedure Inpaint(src, mask, dst: OcvMat; inpaintRadius: Double; flags: Integer); virtual; cdecl; abstract;
    procedure DenoiseTVL1(observations: OcvMatVector; result: OcvMat; lambda: Double; niters: Integer); virtual; cdecl; abstract;
    procedure SeamlessClone(src, dst, mask: OcvMat; cx, cy: Integer; blend: OcvMat; flags: Integer); virtual; cdecl; abstract;
    procedure ColorChange(src, mask, dst: OcvMat; redMul, greenMul, blueMul: Double); virtual; cdecl; abstract;
    procedure IlluminationChange(src, mask, dst: OcvMat; alpha, beta: Double); virtual; cdecl; abstract;
    procedure TextureFlattening(src, mask, dst: OcvMat; lowThreshold, highThreshold: Double; kernelSize: Integer); virtual; cdecl; abstract;
    procedure EdgePreservingFilter(src, dst: OcvMat; flags: Integer; sigmaS, sigmaR: Double); virtual; cdecl; abstract;
    procedure DetailEnhance(src, dst: OcvMat; sigmaS, sigmaR: Double); virtual; cdecl; abstract;
    procedure PencilSketch(src, dst1, dst2: OcvMat; sigmaS, sigmaR, shadeFactor: Double); virtual; cdecl; abstract;
    procedure Stylization(src, dst: OcvMat; sigmaS, sigmaR: Double); virtual; cdecl; abstract;
  end;

  //==========================================================================
  // OcvImgProc：ImgProc 模块的纯函数集合（无内部状态，DLL 内为进程级单例）
  //   方法顺序必须与 C++ 侧 OcvImgProc 完全一致
  //==========================================================================
  OcvImgProc = class
  public
    function  CvtColor(src, dst: OcvMat; code, dstCn: Integer): Integer; virtual; cdecl; abstract;
    procedure ConvertScaleAbs(src, dst: OcvMat; alpha, beta: Double); virtual; cdecl; abstract;
    function  Threshold(src, dst: OcvMat; thresh, maxval: Double; aType: Integer): Integer; virtual; cdecl; abstract;
    procedure AdaptiveThreshold(src, dst: OcvMat; maxValue: Double; adaptiveMethod, thresholdType, blockSize: Integer; C: Double); virtual; cdecl; abstract;
    procedure Blur(src, dst: OcvMat; ksizeW, ksizeH: Integer); virtual; cdecl; abstract;
    procedure GaussianBlur(src, dst: OcvMat; ksizeW, ksizeH: Integer; sigmaX, sigmaY: Double; borderType: Integer); virtual; cdecl; abstract;
    procedure MedianBlur(src, dst: OcvMat; ksize: Integer); virtual; cdecl; abstract;
    procedure BilateralFilter(src, dst: OcvMat; d: Integer; sigmaColor, sigmaSpace: Double; borderType: Integer); virtual; cdecl; abstract;
    procedure BoxFilter(src, dst: OcvMat; ddepth, ksizeW, ksizeH, anchorX, anchorY, normalize, borderType: Integer); virtual; cdecl; abstract;
    procedure Filter2D(src, dst: OcvMat; ddepth: Integer; kernel: OcvMat; anchorX, anchorY: Integer; delta: Double; borderType: Integer); virtual; cdecl; abstract;
    procedure SepFilter2D(src, dst: OcvMat; ddepth: Integer; kernelX, kernelY: OcvMat; anchorX, anchorY: Integer; delta: Double; borderType: Integer); virtual; cdecl; abstract;
    procedure Sobel(src, dst: OcvMat; ddepth, dx, dy, ksize: Integer; scale, delta: Double; borderType: Integer); virtual; cdecl; abstract;
    procedure Scharr(src, dst: OcvMat; ddepth, dx, dy: Integer; scale, delta: Double; borderType: Integer); virtual; cdecl; abstract;
    procedure Laplacian(src, dst: OcvMat; ddepth, ksize: Integer; scale, delta: Double; borderType: Integer); virtual; cdecl; abstract;
    procedure Canny(src, edges: OcvMat; threshold1, threshold2: Double; apertureSize, L2gradient: Integer); virtual; cdecl; abstract;
    function  GetStructuringElement(shape, ksizeW, ksizeH: Integer): OcvMat; virtual; cdecl; abstract;
    procedure Erode(src, dst, kernel: OcvMat; anchorX, anchorY, iterations, borderType: Integer); virtual; cdecl; abstract;
    procedure Dilate(src, dst, kernel: OcvMat; anchorX, anchorY, iterations, borderType: Integer); virtual; cdecl; abstract;
    procedure MorphologyEx(src, dst: OcvMat; op: Integer; kernel: OcvMat; anchorX, anchorY, iterations, borderType: Integer); virtual; cdecl; abstract;
    procedure Resize(src, dst: OcvMat; dsizeW, dsizeH: Integer; fx, fy: Double; interpolation: Integer); virtual; cdecl; abstract;
    procedure WarpAffine(src, dst, m: OcvMat; dsizeW, dsizeH, flags, borderMode: Integer; border0, border1, border2, border3: Double); virtual; cdecl; abstract;
    procedure WarpPerspective(src, dst, m: OcvMat; dsizeW, dsizeH, flags, borderMode: Integer; border0, border1, border2, border3: Double); virtual; cdecl; abstract;
    function  GetRotationMatrix2D(centerX, centerY, angle, scale: Double): OcvMat; virtual; cdecl; abstract;
    procedure InvertAffineTransform(m, dst: OcvMat); virtual; cdecl; abstract;
    procedure Remap(src, dst, map1, map2: OcvMat; interpolation, borderMode: Integer; border0, border1, border2, border3: Double); virtual; cdecl; abstract;
    procedure PyrDown(src, dst: OcvMat; dstW, dstH, borderType: Integer); virtual; cdecl; abstract;
    procedure PyrUp(src, dst: OcvMat; dstW, dstH, borderType: Integer); virtual; cdecl; abstract;
    procedure CopyMakeBorder(src, dst: OcvMat; top, bottom, left, right, borderType: Integer; v0, v1, v2, v3: Double); virtual; cdecl; abstract;
    procedure Transpose(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure Flip(src, dst: OcvMat; flipCode: Integer); virtual; cdecl; abstract;
    procedure FindContours(image, mask: OcvMat; contours: OcvContours; hierarchy: OcvMat; mode, method, offsetX, offsetY: Integer); virtual; cdecl; abstract;
    procedure DrawContours(image: OcvMat; contours: OcvContours; contourIdx: Integer; b, g, r, a: Double; thickness, lineType: Integer; hierarchy: OcvMat; maxLevel, offsetX, offsetY: Integer); virtual; cdecl; abstract;
    function  ContourArea(contours: OcvContours; index, oriented: Integer): Double; virtual; cdecl; abstract;
    function  ArcLength(contours: OcvContours; index, closed: Integer): Double; virtual; cdecl; abstract;
    procedure ApproxPolyDP(contours: OcvContours; index: Integer; approx: OcvPointVector; epsilon: Double; closed: Integer); virtual; cdecl; abstract;
    function  IsContourConvex(contours: OcvContours; index: Integer): Integer; virtual; cdecl; abstract;
    procedure ConvexHull(contours: OcvContours; index: Integer; hull: OcvPointVector; clockwise, returnPoints: Integer); virtual; cdecl; abstract;
    function  BoundingRect(contours: OcvContours; index: Integer; outRect: POcvRect): Integer; virtual; cdecl; abstract;
    function  MinAreaRect(contours: OcvContours; index: Integer; outRect: POcvRotatedRect): Integer; virtual; cdecl; abstract;
    function  MinEnclosingCircle(contours: OcvContours; index: Integer; center: POcvPoint2f; radius: PSingle): Integer; virtual; cdecl; abstract;
    function  MatchShapes(a: OcvContours; ia: Integer; b: OcvContours; ib, method: Integer; parameter: Double): Double; virtual; cdecl; abstract;
    function  PointPolygonTest(contours: OcvContours; index: Integer; x, y: Double; measureDist: Integer): Double; virtual; cdecl; abstract;
    procedure EqualizeHist(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure CalcHist(src, mask, hist: OcvMat; channel, histSize: Integer; rangeMin, rangeMax: Double; accumulate: Integer); virtual; cdecl; abstract;
    procedure CalcBackProject(src, hist, dst: OcvMat; channel: Integer; rangeMin, rangeMax, scale: Double); virtual; cdecl; abstract;
    procedure NormalizeHist(hist: OcvMat; alpha, beta: Double); virtual; cdecl; abstract;
    function  HoughLines(src: OcvMat; lines: OcvFloatVector; rho, theta: Double; threshold: Integer; srn, stn, minTheta, maxTheta: Double): Integer; virtual; cdecl; abstract;
    function  HoughLinesP(src: OcvMat; lines: OcvIntVector; rho, theta: Double; threshold: Integer; minLineLength, maxLineGap: Double): Integer; virtual; cdecl; abstract;
    function  HoughCircles(src: OcvMat; circles: OcvFloatVector; method: Integer; dp, minDist, param1, param2: Double; minRadius, maxRadius: Integer): Integer; virtual; cdecl; abstract;
    procedure MatchTemplate(image, templ, result: OcvMat; method: Integer; mask: OcvMat); virtual; cdecl; abstract;
    function  GoodFeaturesToTrack(image: OcvMat; corners: OcvPointVector; maxCorners: Integer; qualityLevel, minDistance: Double; mask: OcvMat; blockSize, useHarrisDetector: Integer; k: Double): Integer; virtual; cdecl; abstract;
    procedure CornerHarris(src, dst: OcvMat; blockSize, ksize: Integer; k: Double; borderType: Integer); virtual; cdecl; abstract;
    procedure CornerSubPix(image: OcvMat; corners: OcvPoint2fVector; winW, winH, maxCount: Integer; epsilon: Double); virtual; cdecl; abstract;
    procedure DistanceTransform(src, dst: OcvMat; distanceType, maskSize, dstType: Integer); virtual; cdecl; abstract;
    function  ConnectedComponents(image, labels: OcvMat; connectivity, ltype: Integer): Integer; virtual; cdecl; abstract;
    function  ConnectedComponentsWithStats(image, labels, stats, centroids: OcvMat; connectivity, ltype: Integer): Integer; virtual; cdecl; abstract;
    procedure Watershed(image, markers: OcvMat); virtual; cdecl; abstract;
    procedure GrabCut(img, mask: OcvMat; rectX, rectY, rectW, rectH: Integer; bgdModel, fgdModel: OcvMat; iterCount, mode: Integer); virtual; cdecl; abstract;
    function  Moments(src: OcvMat; binaryImage: Integer; sout: POcvMoments): Integer; virtual; cdecl; abstract;
    procedure HuMoments(m: POcvMoments; hu: OcvMat); virtual; cdecl; abstract;
    procedure Line(img: OcvMat; x1, y1, x2, y2: Integer; b, g, r, a: Double; thickness, lineType, shift: Integer); virtual; cdecl; abstract;
    procedure ArrowedLine(img: OcvMat; x1, y1, x2, y2: Integer; b, g, r, a: Double; thickness, lineType, shift: Integer; tipLength: Double); virtual; cdecl; abstract;
    procedure Rectangle(img: OcvMat; x, y, w, h: Integer; b, g, r, a: Double; thickness, lineType, shift: Integer); virtual; cdecl; abstract;
    procedure Circle(img: OcvMat; cx, cy, radius: Integer; b, g, r, a: Double; thickness, lineType, shift: Integer); virtual; cdecl; abstract;
    procedure Ellipse(img: OcvMat; cx, cy, axesW, axesH: Integer; angle, startAngle, endAngle, b, g, r, a: Double; thickness, lineType, shift: Integer); virtual; cdecl; abstract;
    procedure Polylines(img: OcvMat; points: OcvPointVector; closed: Integer; b, g, r, a: Double; thickness, lineType, shift: Integer); virtual; cdecl; abstract;
    procedure FillPoly(img: OcvMat; points: OcvPointVector; b, g, r, a: Double; lineType, shift: Integer); virtual; cdecl; abstract;
    procedure PutText(img: OcvMat; text: PAnsiChar; x, y, fontFace: Integer; fontScale, b, g, r, a: Double; thickness, lineType, bottomLeftOrigin: Integer); virtual; cdecl; abstract;
    function  GetTextSize(text: PAnsiChar; fontFace: Integer; fontScale: Double; thickness: Integer; baseLine, outWidth, outHeight: PInteger): Integer; virtual; cdecl; abstract;
    procedure ApplyColorMap(src, dst: OcvMat; colormap: Integer); virtual; cdecl; abstract;
    procedure Integral(src, sum, sqsum, tilted: OcvMat); virtual; cdecl; abstract;
    procedure Accumulate(src, dst, mask: OcvMat); virtual; cdecl; abstract;
    procedure AccumulateWeighted(src, dst: OcvMat; alpha: Double; mask: OcvMat); virtual; cdecl; abstract;
  end;

var
  /// core 模块的全局单例（单元初始化时创建，无需手工释放）
  Core: OcvCore;
  /// Text 模块的全局单例（单元初始化时创建）
  Text: OcvText;
  /// Shape 模块的全局单例（单元初始化时创建）
  Shape: OcvShape;
  /// Linemod 模块的全局单例（单元初始化时创建）
  Linemod: OcvLinemod;
  /// OptFlow 模块的全局单例（单元初始化时创建）
  OptFlow: OcvOptFlow;
  /// Features 模块的全局单例（单元初始化时创建）
  Features: OcvFeatures;
  /// Xphoto 模块的全局单例（单元初始化时创建）
  Xphoto: OcvXPhoto;
  /// Videoio 模块的全局单例（单元初始化时创建）
  Videoio: OcvVideoIO;
  /// Video 模块的全局单例（单元初始化时创建）
  Video: OcvVideo;
  /// ObjDetect 模块的全局单例（单元初始化时创建）
  ObjDetect: OcvObjDetect;
  /// Intensity 模块的全局单例（单元初始化时创建）
  Intensity: OcvIntensity;
  /// Dnn 模块的全局单例（单元初始化时创建）
  Dnn: OcvDnn;
  /// Calib 模块的全局单例（单元初始化时创建）
  Calib: OcvCalib3D;
  /// ImgCodecs 模块的全局单例（单元初始化时创建）
  ImgCodecs: OcvImgCodecs;
  /// HighGui 模块的全局单例（单元初始化时创建）
  HighGui: OcvHighGui;
  /// XimgProc 模块的全局单例（单元初始化时创建）
  XimgProc: OcvXImgProc;
  /// Photo 模块的全局单例（单元初始化时创建）
  Photo: OcvPhoto;
  /// ImgProc 模块的全局单例（单元初始化时创建）
  ImgProc: OcvImgProc;

  //==========================================================================
  // 工具函数（Delphi 侧实现，用于字符串转换）
  //==========================================================================
  /// string -> UTF-8 PAnsiChar（内部缓冲，下一次调用即失效；仅用于立即传参）
  function  cv4d_UTF8(const S: string): PAnsiChar;
  /// PAnsiChar(UTF-8) -> string
  function  cv4d_String(const P: PAnsiChar): string;

//==============================================================================
//  common 公共单元
//==============================================================================
const
  c_cv4d_version = 'cv4d 1.0 / OpenCV 5';

function  cv4d_GetVersion: PAnsiChar; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_GetVersion';
function  cv4d_GetBuildInfo: PAnsiChar; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_GetBuildInfo';
function  cv4d_GetLastError: PAnsiChar; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_GetLastError';
procedure cv4d_ClearLastError; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_ClearLastError';
function  cv4d_GetTickCount: Double; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_GetTickCount';
function  cv4d_GetTickFrequency: Double; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_GetTickFrequency';
function  cv4d_GetNumThreads: Integer; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_GetNumThreads';
procedure cv4d_SetNumThreads(n: Integer); cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_SetNumThreads';
function  cv4d_MakeType(depth, channels: Integer): Integer; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_MakeType';
function  cv4d_TypeDepth(matType: Integer): Integer; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_TypeDepth';
function  cv4d_TypeChannels(matType: Integer): Integer; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_TypeChannels';

//------------------------------------------------------------------------------
//  容器类工厂
//------------------------------------------------------------------------------
function  CreateOcvIntVector: OcvIntVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvIntVector';
procedure DestroyOcvIntVector(p: OcvIntVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvIntVector';
function  CreateOcvFloatVector: OcvFloatVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFloatVector';
procedure DestroyOcvFloatVector(p: OcvFloatVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFloatVector';
function  CreateOcvDoubleVector: OcvDoubleVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDoubleVector';
procedure DestroyOcvDoubleVector(p: OcvDoubleVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDoubleVector';
function  CreateOcvByteVector: OcvByteVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvByteVector';
procedure DestroyOcvByteVector(p: OcvByteVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvByteVector';
function  CreateOcvPointVector: OcvPointVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPointVector';
procedure DestroyOcvPointVector(p: OcvPointVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvPointVector';
function  CreateOcvPoint2fVector: OcvPoint2fVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPoint2fVector';
procedure DestroyOcvPoint2fVector(p: OcvPoint2fVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvPoint2fVector';
function  CreateOcvRectVector: OcvRectVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRectVector';
procedure DestroyOcvRectVector(p: OcvRectVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvRectVector';
function  CreateOcvKeyPointVector: OcvKeyPointVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvKeyPointVector';
procedure DestroyOcvKeyPointVector(p: OcvKeyPointVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvKeyPointVector';
function  CreateOcvDMatchVector: OcvDMatchVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDMatchVector';
procedure DestroyOcvDMatchVector(p: OcvDMatchVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDMatchVector';
function  CreateOcvMatVector: OcvMatVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvMatVector';
procedure DestroyOcvMatVector(p: OcvMatVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMatVector';
function  CreateOcvContours: OcvContours; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvContours';
procedure DestroyOcvContours(p: OcvContours); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvContours';
function  CreateOcvStringVector: OcvStringVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvStringVector';
procedure DestroyOcvStringVector(p: OcvStringVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvStringVector';

//==============================================================================
//  core 核心模块 —— Mat 生命周期
//==============================================================================
/// 创建 rows x cols 的 Mat。**数据未初始化**（与 cv::Mat 一致，不清零）
///   !! 想要全 0：m.CreateZeros(r, c, t)；单位阵：m.CreateEye(r, c, t)；
///      填充成某个值：m.SetTo(v, v, v, v, nil)
///      忘记初始化矩阵再去参与运算，会得到随机结果（实测见过 tz=1.5e248）
function  CreateOcvMat(rows, cols, matType: Integer): OcvMat; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvMat';
/// 由外部内存创建 Mat（不拷贝，缓冲需比 Mat 活得久）
function  CreateOcvMatFromData(rows, cols, matType: Integer; data: PByte; step: NativeUInt): OcvMat; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvMatFromData';
/// 由字节数组创建 Mat（深拷贝）
function  CreateOcvMatFromBytes(rows, cols, matType: Integer; data: PByte; size: NativeUInt): OcvMat; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvMatFromBytes';
procedure DestroyOcvMat(p: OcvMat); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMat';

//------------------------------------------------------------------------------
//  core —— OcvCore 单例
//------------------------------------------------------------------------------
/// OcvCore 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvCore: OcvCore; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCore';
/// 空操作（保留以统一写法）
procedure DestroyOcvCore(p: OcvCore); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCore';

//------------------------------------------------------------------------------
//  Text —— 单例
//------------------------------------------------------------------------------
/// OcvText 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvText: OcvText; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvText';
/// 空操作（保留以统一写法）
procedure DestroyOcvText(p: OcvText); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvText';

//------------------------------------------------------------------------------
//  Shape —— 单例
//------------------------------------------------------------------------------
/// OcvShape 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvShape: OcvShape; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvShape';
/// 空操作（保留以统一写法）
procedure DestroyOcvShape(p: OcvShape); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvShape';

//------------------------------------------------------------------------------
//  Linemod —— 单例
//------------------------------------------------------------------------------
/// OcvLinemod 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvLinemod: OcvLinemod; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvLinemod';
/// 空操作（保留以统一写法）
procedure DestroyOcvLinemod(p: OcvLinemod); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvLinemod';

//------------------------------------------------------------------------------
//  OptFlow —— 单例
//------------------------------------------------------------------------------
/// OcvOptFlow 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvOptFlow: OcvOptFlow; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlow';
/// 空操作（保留以统一写法）
procedure DestroyOcvOptFlow(p: OcvOptFlow); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvOptFlow';

//------------------------------------------------------------------------------
//  Features —— 单例
//------------------------------------------------------------------------------
/// OcvFeatures 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvFeatures: OcvFeatures; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFeatures';
/// 空操作（保留以统一写法）
procedure DestroyOcvFeatures(p: OcvFeatures); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFeatures';

//------------------------------------------------------------------------------
//  Xphoto —— 单例
//------------------------------------------------------------------------------
/// OcvXPhoto 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvXPhoto: OcvXPhoto; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvXPhoto';
/// 空操作（保留以统一写法）
procedure DestroyOcvXPhoto(p: OcvXPhoto); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvXPhoto';

//------------------------------------------------------------------------------
//  Videoio —— 单例
//------------------------------------------------------------------------------
/// OcvVideoIO 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvVideoIO: OcvVideoIO; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVideoIO';
/// 空操作（保留以统一写法）
procedure DestroyOcvVideoIO(p: OcvVideoIO); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvVideoIO';

//------------------------------------------------------------------------------
//  Video —— 单例
//------------------------------------------------------------------------------
/// OcvVideo 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvVideo: OcvVideo; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVideo';
/// 空操作（保留以统一写法）
procedure DestroyOcvVideo(p: OcvVideo); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvVideo';

//------------------------------------------------------------------------------
//  ObjDetect —— 单例
//------------------------------------------------------------------------------
/// OcvObjDetect 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvObjDetect: OcvObjDetect; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvObjDetect';
/// 空操作（保留以统一写法）
procedure DestroyOcvObjDetect(p: OcvObjDetect); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvObjDetect';

//------------------------------------------------------------------------------
//  Intensity —— 单例
//------------------------------------------------------------------------------
/// OcvIntensity 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvIntensity: OcvIntensity; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvIntensity';
/// 空操作（保留以统一写法）
procedure DestroyOcvIntensity(p: OcvIntensity); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvIntensity';

//------------------------------------------------------------------------------
//  Dnn —— 单例
//------------------------------------------------------------------------------
/// OcvDnn 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvDnn: OcvDnn; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDnn';
/// 空操作（保留以统一写法）
procedure DestroyOcvDnn(p: OcvDnn); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDnn';

//------------------------------------------------------------------------------
//  Calib —— 单例
//------------------------------------------------------------------------------
/// OcvCalib3D 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvCalib3D: OcvCalib3D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCalib3D';
/// 空操作（保留以统一写法）
procedure DestroyOcvCalib3D(p: OcvCalib3D); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCalib3D';

//------------------------------------------------------------------------------
//  ImgCodecs —— 单例
//------------------------------------------------------------------------------
/// OcvImgCodecs 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvImgCodecs: OcvImgCodecs; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvImgCodecs';
/// 空操作（保留以统一写法）
procedure DestroyOcvImgCodecs(p: OcvImgCodecs); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvImgCodecs';

//------------------------------------------------------------------------------
//  HighGui —— 单例
//------------------------------------------------------------------------------
/// OcvHighGui 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvHighGui: OcvHighGui; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvHighGui';
/// 空操作（保留以统一写法）
procedure DestroyOcvHighGui(p: OcvHighGui); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvHighGui';

//------------------------------------------------------------------------------
//  XimgProc —— 单例
//------------------------------------------------------------------------------
/// OcvXImgProc 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvXImgProc: OcvXImgProc; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvXImgProc';
/// 空操作（保留以统一写法）
procedure DestroyOcvXImgProc(p: OcvXImgProc); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvXImgProc';

//------------------------------------------------------------------------------
//  Photo —— 单例
//------------------------------------------------------------------------------
/// OcvPhoto 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvPhoto: OcvPhoto; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPhoto';
/// 空操作（保留以统一写法）
procedure DestroyOcvPhoto(p: OcvPhoto); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvPhoto';

//------------------------------------------------------------------------------
//  ImgProc —— 单例
//------------------------------------------------------------------------------
/// OcvImgProc 无内部状态，DLL 内为进程级单例；重复调用返回同一指针
function  CreateOcvImgProc: OcvImgProc; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvImgProc';
/// 空操作（保留以统一写法）
procedure DestroyOcvImgProc(p: OcvImgProc); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvImgProc';

//==============================================================================
//  imgproc 图像处理模块
//==============================================================================
type
  /// 限制对比度自适应直方图均衡 (cv::CLAHE)
  OcvClahe = class
  public
    procedure Apply(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure SetClipLimit(v: Double); virtual; cdecl; abstract;
    procedure SetTilesGridSize(w, h: Integer); virtual; cdecl; abstract;
    procedure CollectGarbage; virtual; cdecl; abstract;
  end;

function  CreateOcvClahe(clipLimit: Double; tileW, tileH: Integer): OcvClahe; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvClahe';
procedure DestroyOcvClahe(p: OcvClahe); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvClahe';

//------------------------------------------------------------------------------
//  颜色空间 / 类型转换
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  平滑 / 滤波
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  梯度 / 边缘
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  形态学
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  几何变换
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  轮廓
//------------------------------------------------------------------------------
/// mask 为 nil 时直接对 image（8UC1）求轮廓；hierarchy 为 nil 表示不需要层级

//------------------------------------------------------------------------------
//  直方图
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  霍夫变换 / 模板匹配
//------------------------------------------------------------------------------
/// lines 中每 2 个 float 一条线：(rho, theta)
/// lines 中每 4 个 int 一条线段：(x1, y1, x2, y2)
/// circles 中每 3 个 float 一个圆：(x, y, r)

//------------------------------------------------------------------------------
//  角点
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  距离变换 / 连通域 / 分水岭 / GrabCut
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  矩
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  绘图
//------------------------------------------------------------------------------
///  绘图。注意 Rectangle 是 (x, y, w, h) —— 左上角 + 宽高（同 cv::Rect），
///  不是 (x1,y1,x2,y2)；Line 才是两点坐标。

//------------------------------------------------------------------------------
//  其它
//------------------------------------------------------------------------------

/// 容器按下标取值（Hough 结果打包后使用）

//==============================================================================
//  imgcodecs 图像编解码模块
//==============================================================================
/// 读取图像，成功返回 1；失败返回 0（可用 cv4d_GetLastError 查看原因）
/// params 为成对的 (参数ID, 值)，如 [IMWRITE_JPEG_QUALITY, 95]

//==============================================================================
//  videoio 视频读写模块
//==============================================================================
type
  /// 摄像头 / 视频文件读取 (cv::VideoCapture)
  OcvVideoCapture = class
  public
    function  OpenFile(const filename: PAnsiChar; apiPreference: Integer): Boolean; virtual; cdecl; abstract;
    function  OpenDevice(index, apiPreference: Integer): Boolean; virtual; cdecl; abstract;
    function  IsOpened: Boolean; virtual; cdecl; abstract;
    procedure Release; virtual; cdecl; abstract;
    function  Grab: Boolean; virtual; cdecl; abstract;
    function  Retrieve(image: OcvMat; flag: Integer): Boolean; virtual; cdecl; abstract;
    function  Read(image: OcvMat): Boolean; virtual; cdecl; abstract;
    function  SetProp(propId: Integer; value: Double): Boolean; virtual; cdecl; abstract;
    function  GetProp(propId: Integer): Double; virtual; cdecl; abstract;
    function  GetBackendName: PAnsiChar; virtual; cdecl; abstract;
  end;

  /// 视频写入 (cv::VideoWriter)
  OcvVideoWriter = class
  public
    function  OpenFile(const filename: PAnsiChar; fourcc: Integer; fps: Double;
                       frameW, frameH: Integer; isColor: Boolean): Boolean; virtual; cdecl; abstract;
    function  OpenFileEx(const filename: PAnsiChar; apiPreference, fourcc: Integer; fps: Double;
                         frameW, frameH: Integer; isColor: Boolean): Boolean; virtual; cdecl; abstract;
    function  IsOpened: Boolean; virtual; cdecl; abstract;
    procedure Release; virtual; cdecl; abstract;
    procedure Write(image: OcvMat); virtual; cdecl; abstract;
    function  SetProp(propId: Integer; value: Double): Boolean; virtual; cdecl; abstract;
    function  GetProp(propId: Integer): Double; virtual; cdecl; abstract;
    function  GetBackendName: PAnsiChar; virtual; cdecl; abstract;
  end;

function  CreateOcvVideoCapture: OcvVideoCapture; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVideoCapture';
function  CreateOcvVideoCaptureFile(const filename: PAnsiChar; apiPreference: Integer): OcvVideoCapture; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVideoCaptureFile';
function  CreateOcvVideoCaptureDevice(index, apiPreference: Integer): OcvVideoCapture; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVideoCaptureDevice';
procedure DestroyOcvVideoCapture(p: OcvVideoCapture); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvVideoCapture';
function  CreateOcvVideoWriter: OcvVideoWriter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVideoWriter';
function  CreateOcvVideoWriterFile(const filename: PAnsiChar; fourcc: Integer; fps: Double; frameW, frameH: Integer; isColor: Integer): OcvVideoWriter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVideoWriterFile';
procedure DestroyOcvVideoWriter(p: OcvVideoWriter); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvVideoWriter';
/// 由 4 个字符生成 fourcc，例如 Videoio_FourCC('X','V','I','D')

//==============================================================================
//  highgui 窗口显示模块
//==============================================================================
type
  /// 鼠标回调（cdecl，可在 Delphi 中实现）
  TOcvMouseCallback = procedure(event, x, y, flags: Integer; userdata: Pointer); cdecl;


//==============================================================================
//  features 特征检测与匹配模块
//==============================================================================
type
  /// 特征检测器 / 描述子提取器（SIFT、ORB、FAST、GFTT、MSER 等共用）
  OcvFeature2D = class
  public
    procedure Detect(image, mask: OcvMat; keypoints: OcvKeyPointVector); virtual; cdecl; abstract;
    procedure Compute(image: OcvMat; keypoints: OcvKeyPointVector; descriptors: OcvMat); virtual; cdecl; abstract;
    procedure DetectAndCompute(image, mask: OcvMat; keypoints: OcvKeyPointVector; descriptors: OcvMat; useProvidedKeypoints: Boolean); virtual; cdecl; abstract;
    function  DescriptorSize: Integer; virtual; cdecl; abstract;
    function  DescriptorType: Integer; virtual; cdecl; abstract;
    function  DefaultNorm: Integer; virtual; cdecl; abstract;
    function  GetDefaultName: PAnsiChar; virtual; cdecl; abstract;
  end;

  /// 描述子匹配器（BFMatcher / FlannBasedMatcher）
  OcvDescriptorMatcher = class
  public
    procedure Match(query, train: OcvMat; matches: OcvDMatchVector; mask: OcvMat); virtual; cdecl; abstract;
    procedure KnnMatch(query, train: OcvMat; k: Integer; matches: OcvDMatchVector; counts: OcvIntVector); virtual; cdecl; abstract;
    procedure Add(descriptors: OcvMatVector); virtual; cdecl; abstract;
    procedure Train; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    function  IsMaskSupported: Integer; virtual; cdecl; abstract;
  end;

function  CreateOcvSIFT(nfeatures, nOctaveLayers: Integer; contrastThreshold, edgeThreshold, sigma: Double): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSIFT';
function  CreateOcvORB(nfeatures: Integer; scaleFactor: Double; nlevels, edgeThreshold, firstLevel, wtaK, scoreType, patchSize, fastThreshold: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvORB';
function  CreateOcvFastFeatureDetector(threshold, nonmaxSuppression, detType: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFastFeatureDetector';
function  CreateOcvGFTTDetector(maxCorners: Integer; qualityLevel, minDistance: Double; blockSize, useHarrisDetector: Integer; k: Double): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvGFTTDetector';
function  CreateOcvMSER(delta, minArea, maxArea: Integer; maxVariation, minDiversity: Double): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvMSER';
procedure DestroyOcvFeature2D(p: OcvFeature2D); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFeature2D';

function  CreateOcvBFMatcher(normType, crossCheck: Integer): OcvDescriptorMatcher; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBFMatcher';
function  CreateOcvFlannBasedMatcher: OcvDescriptorMatcher; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFlannBasedMatcher';
procedure DestroyOcvDescriptorMatcher(p: OcvDescriptorMatcher); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDescriptorMatcher';

/// 按距离阈值筛选匹配
/// Lowe 比值检验（KnnMatch k=2 结果 -> 优质匹配）

//==============================================================================
//  objdetect 目标检测模块
//==============================================================================
type
  /// 二维码检测 / 解码
  OcvQRCodeDetector = class
  public
    function  DetectAndDecode(img, points: OcvMat): PAnsiChar; virtual; cdecl; abstract;
    function  Detect(img, points: OcvMat): Boolean; virtual; cdecl; abstract;
    function  Decode(img, points, straightCode: OcvMat): PAnsiChar; virtual; cdecl; abstract;
    function  DetectMulti(img, points: OcvMat): Boolean; virtual; cdecl; abstract;
    procedure SetUseAlignmentMarkers(value: Boolean); virtual; cdecl; abstract;
  end;

  /// YN 人脸检测（需要 yunet onnx 模型）
  OcvFaceDetectorYN = class
  public
    procedure SetInputSize(w, h: Integer); virtual; cdecl; abstract;
    procedure SetScoreThreshold(v: Single); virtual; cdecl; abstract;
    procedure SetNMSThreshold(v: Single); virtual; cdecl; abstract;
    procedure SetTopK(v: Integer); virtual; cdecl; abstract;
    /// faces: N x 15 的 CV_32F 矩阵（x, y, w, h, 5 个关键点, score）
    function  Detect(image, faces: OcvMat): Integer; virtual; cdecl; abstract;
  end;

function  CreateOcvQRCodeDetector: OcvQRCodeDetector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvQRCodeDetector';
procedure DestroyOcvQRCodeDetector(p: OcvQRCodeDetector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvQRCodeDetector';
function  CreateOcvFaceDetectorYN(const model, config: PAnsiChar; inputW, inputH: Integer; scoreThreshold, nmsThreshold: Single; topK: Integer): OcvFaceDetectorYN; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFaceDetectorYN';
procedure DestroyOcvFaceDetectorYN(p: OcvFaceDetectorYN); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFaceDetectorYN';

//------------------------------------------------------------------------------
// face 模块：人脸识别（LBPH / EigenFaces / FisherFaces / SFace）
//------------------------------------------------------------------------------
type
  /// 传统人脸识别器。三种算法共用这一套接口。
  ///   Train 的 images 需为同尺寸灰度图（CV_8UC1），labels 为 N x 1 CV_32SC1
  OcvFaceRecognizer = class
  public
    procedure Train(images: OcvMatVector; labels: OcvMat); virtual; cdecl; abstract;
    /// 增量训练，仅 LBPH 支持
    procedure Update(images: OcvMatVector; labels: OcvMat); virtual; cdecl; abstract;
    /// 返回 1 表示预测成功；outLabel / outConfidence 可传 nil
    function  Predict(src: OcvMat; outLabel: PInteger; outConfidence: PDouble): Integer; virtual; cdecl; abstract;
    procedure Write(const fileName: PAnsiChar); virtual; cdecl; abstract;
    procedure Read(const fileName: PAnsiChar); virtual; cdecl; abstract;
    procedure SetLabelInfo(labelId: Integer; const info: PAnsiChar); virtual; cdecl; abstract;
    function  GetLabelInfo(labelId: Integer): PAnsiChar; virtual; cdecl; abstract;
    procedure GetLabelsByString(const str: PAnsiChar; outLabels: OcvIntVector); virtual; cdecl; abstract;
    function  IsEmpty: Integer; virtual; cdecl; abstract;
    function  GetDefaultName: PAnsiChar; virtual; cdecl; abstract;
  end;

  /// SFace 深度学习人脸识别（需要 face_recognition_sface onnx 模型）
  OcvFaceRecognizerSF = class
  public
    /// srcImg 原图 + 人脸框 -> 对齐后的 112x112 人脸
    procedure AlignCrop(srcImg: OcvMat; faceBox: POcvRect; alignedImg: OcvMat); virtual; cdecl; abstract;
    /// 提取 1 x 128 的 CV_32F 特征
    procedure Feature(alignedImg, faceFeature: OcvMat); virtual; cdecl; abstract;
    /// disType: FR_COSINE(0) 余弦相似度 / FR_NORM_L2(1) L2 距离
    function  Match(feature1, feature2: OcvMat; disType: Integer): Double; virtual; cdecl; abstract;
  end;

/// radius=1, neighbors=8, gridX=8, gridY=8, threshold=DBL_MAX
function  CreateOcvLBPHFaceRecognizer(radius, neighbors, gridX, gridY: Integer; threshold: Double): OcvFaceRecognizer; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvLBPHFaceRecognizer';
/// numComponents=0（全保留）, threshold=DBL_MAX
function  CreateOcvEigenFaceRecognizer(numComponents: Integer; threshold: Double): OcvFaceRecognizer; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvEigenFaceRecognizer';
/// numComponents=0（全保留）, threshold=DBL_MAX
function  CreateOcvFisherFaceRecognizer(numComponents: Integer; threshold: Double): OcvFaceRecognizer; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFisherFaceRecognizer';
procedure DestroyOcvFaceRecognizer(p: OcvFaceRecognizer); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFaceRecognizer';
function  CreateOcvFaceRecognizerSF(const model, config: PAnsiChar; backendId, targetId: Integer): OcvFaceRecognizerSF; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFaceRecognizerSF';
procedure DestroyOcvFaceRecognizerSF(p: OcvFaceRecognizerSF); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFaceRecognizerSF';

//==============================================================================
//  calib 相机标定与 3D 视觉模块
//==============================================================================
type
  /// 双目匹配器（StereoBM / StereoSGBM）
  OcvStereoMatcher = class
  public
    procedure Compute(left, right, disparity: OcvMat); virtual; cdecl; abstract;
    procedure SetMinDisparity(v: Integer); virtual; cdecl; abstract;
    procedure SetNumDisparities(v: Integer); virtual; cdecl; abstract;
    procedure SetBlockSize(v: Integer); virtual; cdecl; abstract;
    procedure SetSpeckleWindowSize(v: Integer); virtual; cdecl; abstract;
    procedure SetSpeckleRange(v: Integer); virtual; cdecl; abstract;
    procedure SetDisp12MaxDiff(v: Integer); virtual; cdecl; abstract;
    // ---- 通用 Getter ----
    function  GetMinDisparity: Integer; virtual; cdecl; abstract;
    function  GetNumDisparities: Integer; virtual; cdecl; abstract;
    function  GetBlockSize: Integer; virtual; cdecl; abstract;
    function  GetSpeckleWindowSize: Integer; virtual; cdecl; abstract;
    function  GetSpeckleRange: Integer; virtual; cdecl; abstract;
    function  GetDisp12MaxDiff: Integer; virtual; cdecl; abstract;
    // ---- StereoSGBM 专有 ----
    function  GetPreFilterCap: Integer; virtual; cdecl; abstract;
    procedure SetPreFilterCap(v: Integer); virtual; cdecl; abstract;
    function  GetUniquenessRatio: Integer; virtual; cdecl; abstract;
    procedure SetUniquenessRatio(v: Integer); virtual; cdecl; abstract;
    function  GetP1: Integer; virtual; cdecl; abstract;
    procedure SetP1(v: Integer); virtual; cdecl; abstract;
    function  GetP2: Integer; virtual; cdecl; abstract;
    procedure SetP2(v: Integer); virtual; cdecl; abstract;
    function  GetMode: Integer; virtual; cdecl; abstract;
    procedure SetMode(v: Integer); virtual; cdecl; abstract;
    // ---- StereoBM 专有 ----
    function  GetPreFilterType: Integer; virtual; cdecl; abstract;
    procedure SetPreFilterType(v: Integer); virtual; cdecl; abstract;
    function  GetPreFilterSize: Integer; virtual; cdecl; abstract;
    procedure SetPreFilterSize(v: Integer); virtual; cdecl; abstract;
    function  GetTextureThreshold: Integer; virtual; cdecl; abstract;
    procedure SetTextureThreshold(v: Integer); virtual; cdecl; abstract;
    function  GetSmallerBlockSize: Integer; virtual; cdecl; abstract;
    procedure SetSmallerBlockSize(v: Integer); virtual; cdecl; abstract;
  end;

/// 计算单应矩阵，成功返回 1
function  CreateOcvStereoBM(numDisparities, blockSize: Integer): OcvStereoMatcher; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvStereoBM';
function  CreateOcvStereoSGBM(minDisparity, numDisparities, blockSize, p1, p2, disp12MaxDiff, preFilterCap, uniquenessRatio, speckleWindowSize, speckleRange, mode: Integer): OcvStereoMatcher; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvStereoSGBM';
procedure DestroyOcvStereoMatcher(p: OcvStereoMatcher); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvStereoMatcher';

//==============================================================================
//  photo 计算摄影模块
//==============================================================================

//==============================================================================
//  video 视频分析模块
//==============================================================================
type
  /// 背景分割器（MOG2 / KNN / bgsegm 的 MOG / GMG / CNT / GSOC / LSBP）
  OcvBackgroundSubtractor = class
  public
    /// learningRate < 0 表示自动
    procedure Apply(image, fgmask: OcvMat; learningRate: Double); virtual; cdecl; abstract;
    procedure ApplyToBackground(image, backgroundImage: OcvMat; learningRate: Double); virtual; cdecl; abstract;
    procedure SetHistory(v: Integer); virtual; cdecl; abstract;
    procedure SetVarThreshold(v: Double); virtual; cdecl; abstract;
    /// 注意：形参是 Integer 不是 Boolean（C++ 侧是 int，Boolean 只有 1 字节会破坏调用约定）
    procedure SetDetectShadows(v: Integer); virtual; cdecl; abstract;
  end;

function  CreateOcvBackgroundSubtractorMOG2(history: Integer; varThreshold: Double; detectShadows: Integer): OcvBackgroundSubtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBackgroundSubtractorMOG2';
function  CreateOcvBackgroundSubtractorKNN(history: Integer; dist2Threshold: Double; detectShadows: Integer): OcvBackgroundSubtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBackgroundSubtractorKNN';
procedure DestroyOcvBackgroundSubtractor(p: OcvBackgroundSubtractor); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvBackgroundSubtractor';

//------------------------------------------------------------------------------
// bgsegm 模块：更多背景减除算法 + 合成序列生成器
//------------------------------------------------------------------------------
///  history=200, nmixtures=5, backgroundRatio=0.7, noiseSigma=15
function  CreateOcvBackgroundSubtractorMOG(history, nmixtures: Integer; backgroundRatio, noiseSigma: Double): OcvBackgroundSubtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBackgroundSubtractorMOG';
///  initializationFrames=120, decisionThreshold=0.7
function  CreateOcvBackgroundSubtractorGMG(initializationFrames: Integer; decisionThreshold: Double): OcvBackgroundSubtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBackgroundSubtractorGMG';
///  minPixelStability=15（帧）, useHistory=1, maxPixelStability=900, isParallel=1
function  CreateOcvBackgroundSubtractorCNT(minPixelStability, useHistory, maxPixelStability, isParallel: Integer): OcvBackgroundSubtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBackgroundSubtractorCNT';
///  mc=LSBP_CAMERA_MOTION_COMPENSATION_NONE, nSamples=20, replaceRate=0.003, propagationRate=0.01, hitsThreshold=32
function  CreateOcvBackgroundSubtractorGSOC(mc, nSamples: Integer; replaceRate, propagationRate: Double; hitsThreshold: Integer): OcvBackgroundSubtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBackgroundSubtractorGSOC';
///  mc=LSBP_CAMERA_MOTION_COMPENSATION_NONE, nSamples=20, lsbpRadius=16
function  CreateOcvBackgroundSubtractorLSBP(mc, nSamples, lsbpRadius: Integer): OcvBackgroundSubtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBackgroundSubtractorLSBP';

type
  /// 合成视频序列生成器：不断输出"背景波动 + 运动目标"的帧，方便测背景减除
  OcvSyntheticSequenceGenerator = class
  public
    procedure GetNextFrame(frame, fgmask: OcvMat); virtual; cdecl; abstract;
  end;

function  CreateOcvSyntheticSequenceGenerator(background, obj: OcvMat; amplitude, wavelength, wavespeed, objspeed: Double): OcvSyntheticSequenceGenerator; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSyntheticSequenceGenerator';
procedure DestroyOcvSyntheticSequenceGenerator(p: OcvSyntheticSequenceGenerator); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvSyntheticSequenceGenerator';

//==============================================================================
//  dnn 深度学习模块
//------------------------------------------------------------------------------
//  说明（OpenCV 5 相较 4.x 的重要变化）：
//    * readNetFromCaffe / FromTensorflow / FromDarknet / FromTorch / writeTextGraph
//      已被移除，只保留 ONNX 与 TFLite；其它格式请用 readNet 自动识别。
//    * 非 CPU 后端（CUDA / OpenCL）在 OpenCV 5 的 DNN 引擎中暂不支持。
//    * MatShape 由 std::vector<int> 改为结构体，这里用 OcvIntVector 传递维度即可。
//==============================================================================
type
  /// 深度神经网络（对应 cv::dnn::Net）
  OcvDnnNet = class
  public
    //--- 运行配置 -----------------------------------------------------------
    /// DNN_BACKEND_DEFAULT / DNN_BACKEND_OPENCV / DNN_BACKEND_CUDA / ...
    procedure SetPreferableBackend(backendId: Integer); virtual; cdecl; abstract;
    /// DNN_TARGET_CPU / DNN_TARGET_OPENCL / DNN_TARGET_CUDA / ...
    procedure SetPreferableTarget(targetId: Integer); virtual; cdecl; abstract;
    procedure EnableFusion(fusion: Integer); virtual; cdecl; abstract;
    procedure EnableWinograd(useWinograd: Integer); virtual; cdecl; abstract;
    function  IsEmpty: Integer; virtual; cdecl; abstract;
    procedure FinalizeNet; virtual; cdecl; abstract;

    //--- 输入 ---------------------------------------------------------------
    /// blob 由 Dnn_BlobFromImage 生成
    procedure SetInput(blob: OcvMat; const name: PAnsiChar; scalefactor: Double; mean: TOcvScalar); virtual; cdecl; abstract;
    procedure SetInputsNames(names: OcvStringVector); virtual; cdecl; abstract;
    /// shape 按 NCHW 顺序排列，例如 [1,3,640,640]
    procedure SetInputShape(const inputName: PAnsiChar; shape: OcvIntVector); virtual; cdecl; abstract;

    //--- 前向 ---------------------------------------------------------------
    /// 返回新建的 OcvMat，调用方负责 DestroyOcvMat；outputName 为空表示默认输出
    function  Forward(const outputName: PAnsiChar): OcvMat; virtual; cdecl; abstract;
    /// 指定多个输出层名，结果写入 outBlobs（内部先清空）
    procedure ForwardTo(outNames: OcvStringVector; outBlobs: OcvMatVector); virtual; cdecl; abstract;
    procedure ForwardAll(outBlobs: OcvMatVector); virtual; cdecl; abstract;

    //--- 层信息 -------------------------------------------------------------
    function  GetLayerId(const layer: PAnsiChar): Integer; virtual; cdecl; abstract;
    procedure GetLayerNames(dst: OcvStringVector); virtual; cdecl; abstract;
    procedure GetUnconnectedOutLayers(dst: OcvIntVector); virtual; cdecl; abstract;
    procedure GetUnconnectedOutLayersNames(dst: OcvStringVector); virtual; cdecl; abstract;
    function  GetLayersCount(const layerType: PAnsiChar): Integer; virtual; cdecl; abstract;
    procedure GetLayerTypes(dst: OcvStringVector); virtual; cdecl; abstract;

    //--- 参数 ---------------------------------------------------------------
    procedure SetParamMat(layer, numParam: Integer; blob: OcvMat); virtual; cdecl; abstract;
    procedure SetParamMatByName(const layerName: PAnsiChar; numParam: Integer; blob: OcvMat); virtual; cdecl; abstract;
    procedure GetParamMat(layer, numParam: Integer; dst: OcvMat); virtual; cdecl; abstract;

    //--- 诊断 ---------------------------------------------------------------
    /// 返回网络结构文本（内部缓冲，请立即复制成 string）
    function  Dump: PAnsiChar; virtual; cdecl; abstract;
    procedure DumpToFile(const path: PAnsiChar); virtual; cdecl; abstract;
    procedure DumpToPbtxt(const path: PAnsiChar); virtual; cdecl; abstract;
    /// ModelFormat 枚举值
    function  GetModelFormat: Integer; virtual; cdecl; abstract;
    /// 最近一次前向的总耗时（毫秒）
    function  GetPerfProfileMs: Double; virtual; cdecl; abstract;
    /// 逐层耗时（毫秒）写入 timings，层名写入 names；返回总耗时（毫秒）
    function  GetPerfProfileEx(timings: OcvDoubleVector; names: OcvStringVector): Double; virtual; cdecl; abstract;

    //--- LLM / KV Cache（OpenCV 5 新增）-------------------------------------
    procedure EnableKVCache; virtual; cdecl; abstract;
    procedure DisableKVCache; virtual; cdecl; abstract;
    procedure ResetKVCache; virtual; cdecl; abstract;
    procedure ReserveKVCache(maxSequenceLength: Integer); virtual; cdecl; abstract;
  end;

  /// 高层模型（对应 cv::dnn::Model）：自带预处理 + predict
  OcvDnnModel = class
  public
    procedure SetInputSize(width, height: Integer); virtual; cdecl; abstract;
    procedure SetInputMean(mean: TOcvScalar); virtual; cdecl; abstract;
    procedure SetInputScale(scale: TOcvScalar); virtual; cdecl; abstract;
    procedure SetInputCrop(crop: Integer); virtual; cdecl; abstract;
    procedure SetInputSwapRB(swapRB: Integer); virtual; cdecl; abstract;
    procedure SetOutputNames(outNames: OcvStringVector); virtual; cdecl; abstract;
    /// 一次性设置 scale / size / mean / swapRB / crop
    procedure SetInputParams(scale: Double; width, height: Integer; mean: TOcvScalar; swapRB, crop: Integer); virtual; cdecl; abstract;
    procedure SetPreferableBackend(backendId: Integer); virtual; cdecl; abstract;
    procedure SetPreferableTarget(targetId: Integer); virtual; cdecl; abstract;
    procedure EnableWinograd(useWinograd: Integer); virtual; cdecl; abstract;
    /// 预处理 + 前向，结果写入 outs
    procedure Predict(frame: OcvMat; outs: OcvMatVector); virtual; cdecl; abstract;
  end;

  /// 分类模型
  OcvDnnClassificationModel = class
  public
    procedure SetInputSize(width, height: Integer); virtual; cdecl; abstract;
    procedure SetInputParams(scale: Double; width, height: Integer; mean: TOcvScalar; swapRB, crop: Integer); virtual; cdecl; abstract;
    procedure SetPreferableBackend(backendId: Integer); virtual; cdecl; abstract;
    procedure SetPreferableTarget(targetId: Integer); virtual; cdecl; abstract;
    /// 返回 classId，置信度写入 confOut
    function  Classify(frame: OcvMat; confOut: PDouble): Integer; virtual; cdecl; abstract;
  end;

  /// 分割模型
  OcvDnnSegmentationModel = class
  public
    procedure SetInputSize(width, height: Integer); virtual; cdecl; abstract;
    procedure SetInputParams(scale: Double; width, height: Integer; mean: TOcvScalar; swapRB, crop: Integer); virtual; cdecl; abstract;
    procedure SetPreferableBackend(backendId: Integer); virtual; cdecl; abstract;
    procedure SetPreferableTarget(targetId: Integer); virtual; cdecl; abstract;
    procedure Segment(frame, mask: OcvMat); virtual; cdecl; abstract;
  end;

  /// 关键点模型
  OcvDnnKeypointsModel = class
  public
    procedure SetInputSize(width, height: Integer); virtual; cdecl; abstract;
    procedure SetInputParams(scale: Double; width, height: Integer; mean: TOcvScalar; swapRB, crop: Integer); virtual; cdecl; abstract;
    procedure SetPreferableBackend(backendId: Integer); virtual; cdecl; abstract;
    procedure SetPreferableTarget(targetId: Integer); virtual; cdecl; abstract;
    procedure Estimate(frame: OcvMat; thresh: Double; pts: OcvPoint2fVector); virtual; cdecl; abstract;
  end;

  /// 检测模型（SSD / Faster R-CNN / YOLO 等）
  OcvDnnDetectionModel = class
  public
    procedure SetInputSize(width, height: Integer); virtual; cdecl; abstract;
    procedure SetInputParams(scale: Double; width, height: Integer; mean: TOcvScalar; swapRB, crop: Integer); virtual; cdecl; abstract;
    procedure SetPreferableBackend(backendId: Integer); virtual; cdecl; abstract;
    procedure SetPreferableTarget(targetId: Integer); virtual; cdecl; abstract;
    procedure SetNmsAcrossClasses(value: Integer); virtual; cdecl; abstract;
    function  GetNmsAcrossClasses: Integer; virtual; cdecl; abstract;
    /// 输出三个平行数组：类别、置信度、外接矩形
    procedure Detect(frame: OcvMat; confThreshold, nmsThreshold: Single;
                     classIds: OcvIntVector; confidences: OcvFloatVector; boxes: OcvRectVector); virtual; cdecl; abstract;
  end;

//--- 工厂 ----------------------------------------------------------------
function  CreateOcvDnnNet: OcvDnnNet; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDnnNet';
procedure DestroyOcvDnnNet(p: OcvDnnNet); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDnnNet';
/// modelFile: 权重文件（.onnx/.pb/.tflite/.caffemodel 等）；config: 配置文（可传 nil）
function  CreateOcvDnnModel(const modelFile, config: PAnsiChar): OcvDnnModel; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDnnModel';
procedure DestroyOcvDnnModel(p: OcvDnnModel); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDnnModel';
function  CreateOcvDnnClassificationModel(const modelFile, config: PAnsiChar): OcvDnnClassificationModel; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDnnClassificationModel';
procedure DestroyOcvDnnClassificationModel(p: OcvDnnClassificationModel); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDnnClassificationModel';
function  CreateOcvDnnSegmentationModel(const modelFile, config: PAnsiChar): OcvDnnSegmentationModel; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDnnSegmentationModel';
procedure DestroyOcvDnnSegmentationModel(p: OcvDnnSegmentationModel); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDnnSegmentationModel';
function  CreateOcvDnnKeypointsModel(const modelFile, config: PAnsiChar): OcvDnnKeypointsModel; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDnnKeypointsModel';
procedure DestroyOcvDnnKeypointsModel(p: OcvDnnKeypointsModel); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDnnKeypointsModel';
function  CreateOcvDnnDetectionModel(const modelFile, config: PAnsiChar): OcvDnnDetectionModel; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDnnDetectionModel';
procedure DestroyOcvDnnDetectionModel(p: OcvDnnDetectionModel); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDnnDetectionModel';

//--- 预处理 / 后处理 -----------------------------------------------------
/// 生成 NCHW 四维 blob；size 传 (0,0) 表示使用原尺寸；ddepth 用 CV_32F
/// 把 NCHW blob 拆回图像列表，返回图像数量

/// 自动识别格式读取网络（OpenCV 5 支持 .onnx 与 .xml/.bin）
function  Dnn_ReadNet(const modelFile, config, framework: PAnsiChar): OcvDnnNet; cdecl; external c_strOpenCV4DelphiDllName name 'Dnn_ReadNet';
function  Dnn_ReadNetFromONNX(const onnxFile: PAnsiChar; const reserved: PAnsiChar): OcvDnnNet; cdecl; external c_strOpenCV4DelphiDllName name 'Dnn_ReadNetFromONNX';
function  Dnn_ReadNetFromTFLite(const tfliteFile: PAnsiChar; const reserved: PAnsiChar): OcvDnnNet; cdecl; external c_strOpenCV4DelphiDllName name 'Dnn_ReadNetFromTFLite';

/// 枚举可用后端 / 目标，返回可用组合数量（字符串形式）

/// 非极大值抑制：indices 输出保留下来的下标
/// method: DNN_SOFT_NMSMETHOD_LINEAR / DNN_SOFT_NMSMETHOD_GAUSSIAN


//==============================================================================
//  ml 机器学习模块
//------------------------------------------------------------------------------
//  用法概要：
//    svm := Ml_CreateSVM;
//    svm.SetType(ML_SVM_C_SVC); svm.SetKernel(ML_SVM_RBF);
//    svm.SetC(1.0); svm.SetGamma(0.5);
//    svm.TrainMat(samples, ML_ROW_SAMPLE, responses);
//    svm.Predict(test, results, 0);
//    svm.Save('model.yml');
//==============================================================================
type
  /// 训练数据容器（对应 cv::ml::TrainData）
  OcvMlTrainData = class
  public
    function  GetNSamples: Integer; virtual; cdecl; abstract;
    function  GetNTrainSamples: Integer; virtual; cdecl; abstract;
    function  GetNTestSamples: Integer; virtual; cdecl; abstract;
    function  GetNVars: Integer; virtual; cdecl; abstract;
    function  GetLayout: Integer; virtual; cdecl; abstract;
    procedure GetSamples(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetResponses(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetTrainSamples(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetTrainResponses(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetTestSamples(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetTestResponses(dst: OcvMat); virtual; cdecl; abstract;
    procedure SetTrainTestSplit(count: Integer; shuffle: Integer); virtual; cdecl; abstract;
    procedure SetTrainTestSplitRatio(ratio: Double; shuffle: Integer); virtual; cdecl; abstract;
    procedure ShuffleTrainTest; virtual; cdecl; abstract;
  end;

  /// 所有机器学习模型的基类（对应 cv::ml::StatModel）
  OcvMlStatModel = class
  public
    /// layout: ML_ROW_SAMPLE / ML_COL_SAMPLE
    function  TrainMat(samples: OcvMat; layout: Integer; responses: OcvMat): Integer; virtual; cdecl; abstract;
    function  TrainData(data: OcvMlTrainData; flags: Integer): Integer; virtual; cdecl; abstract;
    /// flags: 0 普通预测；ML_STAT_RAW_OUTPUT / ML_STAT_COMPRESSED_INPUT 等
    function  Predict(samples, results: OcvMat; flags: Integer): Single; virtual; cdecl; abstract;
    /// 在训练集上的误差率
    function  CalcError(samples: OcvMat; layout: Integer; responses, respOut: OcvMat): Single; virtual; cdecl; abstract;
    function  GetVarCount: Integer; virtual; cdecl; abstract;
    function  IsTrained: Integer; virtual; cdecl; abstract;
    function  IsClassifier: Integer; virtual; cdecl; abstract;
    function  IsEmpty: Integer; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Save(const path: PAnsiChar); virtual; cdecl; abstract;
    function  GetDefaultName: PAnsiChar; virtual; cdecl; abstract;
  end;

  /// 支持向量机
  OcvMlSVM = class(OcvMlStatModel)
  public
    function  GetType: Integer; virtual; cdecl; abstract;
    procedure SetType(v: Integer); virtual; cdecl; abstract;
    function  GetGamma: Double; virtual; cdecl; abstract;
    procedure SetGamma(v: Double); virtual; cdecl; abstract;
    function  GetCoef0: Double; virtual; cdecl; abstract;
    procedure SetCoef0(v: Double); virtual; cdecl; abstract;
    function  GetDegree: Double; virtual; cdecl; abstract;
    procedure SetDegree(v: Double); virtual; cdecl; abstract;
    function  GetC: Double; virtual; cdecl; abstract;
    procedure SetC(v: Double); virtual; cdecl; abstract;
    function  GetNu: Double; virtual; cdecl; abstract;
    procedure SetNu(v: Double); virtual; cdecl; abstract;
    function  GetP: Double; virtual; cdecl; abstract;
    procedure SetP(v: Double); virtual; cdecl; abstract;
    function  GetKernelType: Integer; virtual; cdecl; abstract;
    procedure SetKernel(v: Integer); virtual; cdecl; abstract;
    procedure GetClassWeights(dst: OcvMat); virtual; cdecl; abstract;
    procedure SetClassWeights(val: OcvMat); virtual; cdecl; abstract;
    procedure GetTermCriteria(dst: POcvTermCriteria); virtual; cdecl; abstract;
    procedure SetTermCriteria(v: POcvTermCriteria); virtual; cdecl; abstract;
    /// 自动网格搜索（使用 OpenCV 默认网格）
    function  TrainAuto(samples: OcvMat; layout: Integer; responses: OcvMat; kFold: Integer): Integer; virtual; cdecl; abstract;
    procedure GetSupportVectors(dst: OcvMat); virtual; cdecl; abstract;
    function  GetDecisionFunction(i: Integer; alpha, svidx: OcvMat): Double; virtual; cdecl; abstract;
  end;

  /// K 近邻
  OcvMlKNearest = class(OcvMlStatModel)
  public
    function  GetDefaultK: Integer; virtual; cdecl; abstract;
    procedure SetDefaultK(v: Integer); virtual; cdecl; abstract;
    function  GetIsClassifier: Integer; virtual; cdecl; abstract;
    procedure SetIsClassifier(v: Integer); virtual; cdecl; abstract;
    function  GetEmax: Integer; virtual; cdecl; abstract;
    procedure SetEmax(v: Integer); virtual; cdecl; abstract;
    function  GetAlgorithmType: Integer; virtual; cdecl; abstract;
    procedure SetAlgorithmType(v: Integer); virtual; cdecl; abstract;
    function  FindNearest(samples: OcvMat; k: Integer; results, neighborResponses, dist: OcvMat): Single; virtual; cdecl; abstract;
  end;

  /// 正态贝叶斯分类器
  OcvMlNormalBayes = class(OcvMlStatModel)
  public
    function  PredictProb(inputs, outputs, outputProbs: OcvMat; flags: Integer): Single; virtual; cdecl; abstract;
  end;

  /// 多层感知机（神经网络）
  OcvMlANNMLP = class(OcvMlStatModel)
  public
    procedure SetTrainMethod(method: Integer; param1, param2: Double); virtual; cdecl; abstract;
    function  GetTrainMethod: Integer; virtual; cdecl; abstract;
    procedure SetActivationFunction(atype: Integer; param1, param2: Double); virtual; cdecl; abstract;
    /// sizes 为 1xN 的 CV_32S Mat，例如 [2, 64, 16, 1]
    procedure SetLayerSizes(sizes: OcvMat); virtual; cdecl; abstract;
    procedure GetLayerSizes(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetTermCriteria(dst: POcvTermCriteria); virtual; cdecl; abstract;
    procedure SetTermCriteria(v: POcvTermCriteria); virtual; cdecl; abstract;
    function  GetBackpropWeightScale: Double; virtual; cdecl; abstract;
    procedure SetBackpropWeightScale(v: Double); virtual; cdecl; abstract;
    function  GetBackpropMomentumScale: Double; virtual; cdecl; abstract;
    procedure SetBackpropMomentumScale(v: Double); virtual; cdecl; abstract;
    function  GetRpropDW0: Double; virtual; cdecl; abstract;
    procedure SetRpropDW0(v: Double); virtual; cdecl; abstract;
    function  GetRpropDWPlus: Double; virtual; cdecl; abstract;
    procedure SetRpropDWPlus(v: Double); virtual; cdecl; abstract;
    function  GetRpropDWMinus: Double; virtual; cdecl; abstract;
    procedure SetRpropDWMinus(v: Double); virtual; cdecl; abstract;
    function  GetRpropDWMin: Double; virtual; cdecl; abstract;
    procedure SetRpropDWMin(v: Double); virtual; cdecl; abstract;
    function  GetRpropDWMax: Double; virtual; cdecl; abstract;
    procedure SetRpropDWMax(v: Double); virtual; cdecl; abstract;
    procedure GetWeights(layerIdx: Integer; dst: OcvMat); virtual; cdecl; abstract;
  end;

  /// 决策树（RTrees / Boost 的基类）
  OcvMlDTrees = class(OcvMlStatModel)
  public
    function  GetMaxCategories: Integer; virtual; cdecl; abstract;
    procedure SetMaxCategories(v: Integer); virtual; cdecl; abstract;
    function  GetMaxDepth: Integer; virtual; cdecl; abstract;
    procedure SetMaxDepth(v: Integer); virtual; cdecl; abstract;
    function  GetMinSampleCount: Integer; virtual; cdecl; abstract;
    procedure SetMinSampleCount(v: Integer); virtual; cdecl; abstract;
    function  GetCVFolds: Integer; virtual; cdecl; abstract;
    procedure SetCVFolds(v: Integer); virtual; cdecl; abstract;
    function  GetUseSurrogates: Integer; virtual; cdecl; abstract;
    procedure SetUseSurrogates(v: Integer); virtual; cdecl; abstract;
    function  GetUse1SERule: Integer; virtual; cdecl; abstract;
    procedure SetUse1SERule(v: Integer); virtual; cdecl; abstract;
    function  GetTruncatePrunedTree: Integer; virtual; cdecl; abstract;
    procedure SetTruncatePrunedTree(v: Integer); virtual; cdecl; abstract;
    function  GetRegressionAccuracy: Double; virtual; cdecl; abstract;
    procedure SetRegressionAccuracy(v: Double); virtual; cdecl; abstract;
  end;

  /// 随机森林
  OcvMlRTrees = class(OcvMlDTrees)
  public
    function  GetCalculateVarImportance: Integer; virtual; cdecl; abstract;
    procedure SetCalculateVarImportance(v: Integer); virtual; cdecl; abstract;
    function  GetActiveVarCount: Integer; virtual; cdecl; abstract;
    procedure SetActiveVarCount(v: Integer); virtual; cdecl; abstract;
    procedure GetRtTermCriteria(dst: POcvTermCriteria); virtual; cdecl; abstract;
    procedure SetRtTermCriteria(v: POcvTermCriteria); virtual; cdecl; abstract;
    procedure GetVarImportance(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetVotes(samples, results: OcvMat; flags: Integer); virtual; cdecl; abstract;
  end;

  /// 提升树
  OcvMlBoost = class(OcvMlDTrees)
  public
    function  GetBoostType: Integer; virtual; cdecl; abstract;
    procedure SetBoostType(v: Integer); virtual; cdecl; abstract;
    function  GetWeakCount: Integer; virtual; cdecl; abstract;
    procedure SetWeakCount(v: Integer); virtual; cdecl; abstract;
    function  GetWeightTrimRate: Double; virtual; cdecl; abstract;
    procedure SetWeightTrimRate(v: Double); virtual; cdecl; abstract;
  end;

  /// 期望最大化（高斯混合聚类）
  OcvMlEM = class(OcvMlStatModel)
  public
    function  GetClustersNumber: Integer; virtual; cdecl; abstract;
    procedure SetClustersNumber(v: Integer); virtual; cdecl; abstract;
    function  GetCovarianceMatrixType: Integer; virtual; cdecl; abstract;
    procedure SetCovarianceMatrixType(v: Integer); virtual; cdecl; abstract;
    procedure GetEmTermCriteria(dst: POcvTermCriteria); virtual; cdecl; abstract;
    procedure SetEmTermCriteria(v: POcvTermCriteria); virtual; cdecl; abstract;
    procedure GetWeights(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetMeans(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetCovs(dst: OcvMatVector); virtual; cdecl; abstract;
    function  TrainE(samples, means0, covs0, weights0, logLikelihoods, labels, probs: OcvMat): Integer; virtual; cdecl; abstract;
    function  TrainM(samples, probs0, logLikelihoods, labels, probs: OcvMat): Integer; virtual; cdecl; abstract;
    /// 返回 logLikelihood，likelihood 写入 outLikelihood
    function  Predict2(sample: OcvMat; outLikelihood: PDouble; probs: OcvMat): Double; virtual; cdecl; abstract;
  end;

  /// 逻辑回归
  OcvMlLogisticRegression = class(OcvMlStatModel)
  public
    function  GetLearningRate: Double; virtual; cdecl; abstract;
    procedure SetLearningRate(v: Double); virtual; cdecl; abstract;
    function  GetIterations: Integer; virtual; cdecl; abstract;
    procedure SetIterations(v: Integer); virtual; cdecl; abstract;
    function  GetRegularization: Integer; virtual; cdecl; abstract;
    procedure SetRegularization(v: Integer); virtual; cdecl; abstract;
    function  GetLrTrainMethod: Integer; virtual; cdecl; abstract;
    procedure SetLrTrainMethod(v: Integer); virtual; cdecl; abstract;
    function  GetMiniBatchSize: Integer; virtual; cdecl; abstract;
    procedure SetMiniBatchSize(v: Integer); virtual; cdecl; abstract;
    procedure GetLrTermCriteria(dst: POcvTermCriteria); virtual; cdecl; abstract;
    procedure SetLrTermCriteria(v: POcvTermCriteria); virtual; cdecl; abstract;
  end;

//--- 训练数据 ------------------------------------------------------------
function  Ml_TrainDataCreate(samples: OcvMat; layout: Integer; responses: OcvMat): OcvMlTrainData; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_TrainDataCreate';
procedure DestroyOcvMlTrainData(p: OcvMlTrainData); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlTrainData';

//--- 模型创建 / 加载 / 释放 ----------------------------------------------
function  Ml_CreateSVM: OcvMlSVM; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_CreateSVM';
function  Ml_CreateKNearest: OcvMlKNearest; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_CreateKNearest';
function  Ml_CreateNormalBayes: OcvMlNormalBayes; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_CreateNormalBayes';
function  Ml_CreateANNMLP: OcvMlANNMLP; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_CreateANNMLP';
function  Ml_CreateDTrees: OcvMlDTrees; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_CreateDTrees';
function  Ml_CreateRTrees: OcvMlRTrees; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_CreateRTrees';
function  Ml_CreateBoost: OcvMlBoost; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_CreateBoost';
function  Ml_CreateEM: OcvMlEM; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_CreateEM';
function  Ml_CreateLogisticRegression: OcvMlLogisticRegression; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_CreateLogisticRegression';

function  Ml_LoadSVM(const path: PAnsiChar): OcvMlSVM; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_LoadSVM';
function  Ml_LoadKNearest(const path: PAnsiChar): OcvMlKNearest; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_LoadKNearest';
function  Ml_LoadNormalBayes(const path: PAnsiChar): OcvMlNormalBayes; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_LoadNormalBayes';
function  Ml_LoadANNMLP(const path: PAnsiChar): OcvMlANNMLP; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_LoadANNMLP';
function  Ml_LoadDTrees(const path: PAnsiChar): OcvMlDTrees; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_LoadDTrees';
function  Ml_LoadRTrees(const path: PAnsiChar): OcvMlRTrees; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_LoadRTrees';
function  Ml_LoadBoost(const path: PAnsiChar): OcvMlBoost; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_LoadBoost';
function  Ml_LoadEM(const path: PAnsiChar): OcvMlEM; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_LoadEM';
function  Ml_LoadLogisticRegression(const path: PAnsiChar): OcvMlLogisticRegression; cdecl; external c_strOpenCV4DelphiDllName name 'Ml_LoadLogisticRegression';

procedure DestroyOcvMlStatModel(p: OcvMlStatModel); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlStatModel';
procedure DestroyOcvMlSVM(p: OcvMlSVM); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlSVM';
procedure DestroyOcvMlKNearest(p: OcvMlKNearest); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlKNearest';
procedure DestroyOcvMlNormalBayes(p: OcvMlNormalBayes); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlNormalBayes';
procedure DestroyOcvMlANNMLP(p: OcvMlANNMLP); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlANNMLP';
procedure DestroyOcvMlDTrees(p: OcvMlDTrees); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlDTrees';
procedure DestroyOcvMlRTrees(p: OcvMlRTrees); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlRTrees';
procedure DestroyOcvMlBoost(p: OcvMlBoost); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlBoost';
procedure DestroyOcvMlEM(p: OcvMlEM); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlEM';
procedure DestroyOcvMlLogisticRegression(p: OcvMlLogisticRegression); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMlLogisticRegression';


//==============================================================================
//  xfeatures2d 扩展特征模块（OpenCV contrib）
//------------------------------------------------------------------------------
//  注意（OpenCV 5 变化）：
//    BRISK / KAZE / AKAZE / AgastFeatureDetector 已从 features 主模块
//    移到 xfeatures2d（命名空间 cv::xfeatures2d），本段提供它们的创建函数。
//    所有函数都返回 OcvFeature2D，可直接用于 Features_DrawKeypoints、
//    OcvDescriptorMatcher 等既有接口。
//==============================================================================
// （无新增类，全部复用 OcvFeature2D）

//--- 描述子提取器 -------------------------------------------------------

/// FREAK 描述子
function  CreateOcvFREAK(orientationNormalized, scaleNormalized: Integer; patternScale: Double; nOctaves: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFREAK';
function  CreateOcvStarDetector(maxSize, responseThreshold, lineThresholdProjected, lineThresholdBinarized, suppressNonmaxSize: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvStarDetector';
function  CreateOcvBriefDescriptorExtractor(bytes, useOrientation: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBriefDescriptorExtractor';
function  CreateOcvLUCID(lucidKernel, blurKernel: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvLUCID';
function  CreateOcvLATCH(bytes, rotationInvariance, halfSsdSize: Integer; sigma: Double): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvLATCH';
/// nBits：XFEATURES2D_BEBLID_SIZE_512_BITS(100) / SIZE_256_BITS(101)
function  CreateOcvBEBLID(scaleFactor: Double; nBits: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBEBLID';
function  CreateOcvTEBLID(scaleFactor: Double; nBits: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTEBLID';
function  CreateOcvDAISY(radius: Double; qRadius, qTheta, qHist, norm, interpolation, useOrientation: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDAISY';
function  CreateOcvMSDDetector(patchRadius, searchAreaRadius, nmsRadius, nmsScaleRadius: Integer; thSaliency: Double; kNN: Integer; scaleFactor: Double; nScales: Integer; computeOrientation: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvMSDDetector';
function  CreateOcvVGG(desc: Integer; isigma: Double; imgNormalize, useScaleOrientation: Integer; scaleFactor: Double; dscNormalize: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVGG';
function  CreateOcvBoostDesc(desc, useScaleOrientation: Integer; scaleFactor: Double): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBoostDesc';

//--- 检测器 -------------------------------------------------------------
function  CreateOcvHarrisLaplace(numOctaves: Integer; cornThresh, dogThresh: Double; maxCorners, numLayers: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvHarrisLaplace';
function  CreateOcvTBMR(minArea: Integer; maxAreaRelative, scaleFactor: Double; nScales: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTBMR';

//--- 已移入 xfeatures2d 的经典算法 ---------------------------------------
function  CreateOcvBRISK(thresh, octaves: Integer; patternScale: Double): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBRISK';
function  CreateOcvAgastFeatureDetector(threshold, nonmaxSuppression, detType: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvAgastFeatureDetector';
function  CreateOcvKAZE(extended, upright: Integer; threshold: Double; nOctaves, nOctaveLayers, diffusivity: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvKAZE';
function  CreateOcvAKAZE(descriptorType, descriptorSize, descriptorChannels: Integer; threshold: Double; nOctaves, nOctaveLayers, diffusivity, maxPoints: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvAKAZE';

//==============================================================================
//  features 模块中 OpenCV 5 新增的深度模型特征
//------------------------------------------------------------------------------
//  说明：DISK / XFeat / ALIKED / LightGlue 都需要配套的 onnx 模型文件
//        （OpenCV 官方 models 仓库可下载），首次使用请传入模型路径。
//==============================================================================
/// 模型文件路径传 nil 或空串会失败；backendId/targetId 见 DNN_BACKEND_* / DNN_TARGET_*
function  CreateOcvDISK(const modelPath: PAnsiChar; maxKeypoints: Integer; scoreThreshold: Double; imageW, imageH, backendId, targetId: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDISK';
function  CreateOcvXFeat(const modelPath: PAnsiChar; maxKeypoints: Integer; scoreThreshold: Double; inputW, inputH, backendId, targetId: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvXFeat';
function  CreateOcvALIKED(const modelPath: PAnsiChar; backendId, targetId: Integer): OcvFeature2D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvALIKED';
/// type：XFEATURES2D_LG_ALIKED(0) / XFEATURES2D_LG_DISK(1)
function  CreateOcvLightGlueMatcher(const modelPath: PAnsiChar; scoreThreshold: Double; backendId, targetId, matcherType: Integer): OcvDescriptorMatcher; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvLightGlueMatcher';


//==============================================================================
//  img_hash 图像哈希模块
//------------------------------------------------------------------------------
//  用法:
//    h := CreateOcvPHash;
//    h.Compute(img1, hash1);  h.Compute(img2, hash2);
//    d := h.Compare(hash1, hash2);   // 越小越相似
//==============================================================================
type
  /// 图像哈希（AverageHash / BlockMeanHash / ColorMomentHash /
  ///           MarrHildrethHash / PHash / RadialVarianceHash 共用）
  OcvImgHash = class
  public
    procedure Compute(input, hash: OcvMat); virtual; cdecl; abstract;
    function  Compare(hashOne, hashTwo: OcvMat): Double; virtual; cdecl; abstract;
    /// BlockMeanHash：0 = 按列分块，1 = 按行分块
    procedure SetMode(mode: Integer); virtual; cdecl; abstract;
    /// MarrHildrethHash 核参数
    procedure SetKernelParam(alpha, scale: Double); virtual; cdecl; abstract;
    /// RadialVarianceHash 参数
    procedure SetSigma(sigma: Double); virtual; cdecl; abstract;
    procedure SetNumOfAngleLine(n: Integer); virtual; cdecl; abstract;
  end;

function  CreateOcvAverageHash: OcvImgHash; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvAverageHash';
function  CreateOcvBlockMeanHash: OcvImgHash; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvBlockMeanHash';
function  CreateOcvColorMomentHash: OcvImgHash; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvColorMomentHash';
function  CreateOcvMarrHildrethHash: OcvImgHash; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvMarrHildrethHash';
function  CreateOcvPHash: OcvImgHash; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPHash';
function  CreateOcvRadialVarianceHash: OcvImgHash; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRadialVarianceHash';
procedure DestroyOcvImgHash(p: OcvImgHash); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvImgHash';

//==============================================================================
//  intensity_transform 亮度变换模块
//==============================================================================
/// 低照度增强


//==============================================================================
//  xphoto 扩展照片处理模块
//==============================================================================
type
  /// 白平衡（SimpleWB / GrayworldWB / LearningBasedWB 共用）
  OcvWhiteBalancer = class
  public
    procedure BalanceWhite(src, dst: OcvMat); virtual; cdecl; abstract;
    //--- SimpleWB ---
    function  GetInputMin: Double; virtual; cdecl; abstract;
    procedure SetInputMin(v: Double); virtual; cdecl; abstract;
    function  GetInputMax: Double; virtual; cdecl; abstract;
    procedure SetInputMax(v: Double); virtual; cdecl; abstract;
    function  GetOutputMin: Double; virtual; cdecl; abstract;
    procedure SetOutputMin(v: Double); virtual; cdecl; abstract;
    function  GetOutputMax: Double; virtual; cdecl; abstract;
    procedure SetOutputMax(v: Double); virtual; cdecl; abstract;
    function  GetP: Double; virtual; cdecl; abstract;
    procedure SetP(v: Double); virtual; cdecl; abstract;
    //--- GrayworldWB ---
    function  GetSaturationThreshold: Double; virtual; cdecl; abstract;
    procedure SetSaturationThreshold(v: Double); virtual; cdecl; abstract;
    //--- LearningBasedWB ---
    function  GetRangeMaxVal: Integer; virtual; cdecl; abstract;
    procedure SetRangeMaxVal(v: Integer); virtual; cdecl; abstract;
    function  GetHistBinNum: Integer; virtual; cdecl; abstract;
    procedure SetHistBinNum(v: Integer); virtual; cdecl; abstract;
    procedure ExtractSimpleFeatures(src, dst: OcvMat); virtual; cdecl; abstract;
  end;

/// 油画效果，code 取 CV_8UC1 / CV_8UC3
/// 简化版（按通道数自动选择 code）
/// 按通道增益做白平衡

function  CreateOcvSimpleWB: OcvWhiteBalancer; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSimpleWB';
function  CreateOcvGrayworldWB: OcvWhiteBalancer; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvGrayworldWB';
function  CreateOcvLearningBasedWB: OcvWhiteBalancer; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvLearningBasedWB';
procedure DestroyOcvWhiteBalancer(p: OcvWhiteBalancer); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvWhiteBalancer';


//==============================================================================
//  dnn_superres 深度学习超分辨率模块
//------------------------------------------------------------------------------
//  用法:
//    sr := CreateOcvDnnSuperRes;
//    sr.ReadModel('ESPCN_x4.pb');  sr.SetModel('espcn', 4);
//    sr.Upsample(src, dst);
//==============================================================================
type
  OcvDnnSuperRes = class
  public
    procedure ReadModel(const path: PAnsiChar); virtual; cdecl; abstract;
    /// algo: 'edsr' / 'espcn' / 'fsrcnn' / 'lapsrn'
    procedure SetModel(const algo: PAnsiChar; scale: Integer); virtual; cdecl; abstract;
    procedure SetPreferableBackend(backendId: Integer); virtual; cdecl; abstract;
    procedure SetPreferableTarget(targetId: Integer); virtual; cdecl; abstract;
    procedure Upsample(img, result: OcvMat); virtual; cdecl; abstract;
    function  GetScale: Integer; virtual; cdecl; abstract;
    function  GetAlgorithm: PAnsiChar; virtual; cdecl; abstract;
  end;

function  CreateOcvDnnSuperRes: OcvDnnSuperRes; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDnnSuperRes';
procedure DestroyOcvDnnSuperRes(p: OcvDnnSuperRes); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDnnSuperRes';

//==============================================================================
//  wechat_qrcode 微信二维码模块
//------------------------------------------------------------------------------
//  说明: 需要两个 onnx 模型（detect.onnx / sr.onnx），
//        官方模型在 opencv_3rdparty 的 wechat_qrcode 目录。
//==============================================================================
type
  OcvWeChatQRCode = class
  public
    /// 返回识别到的二维码数量；texts 为解码内容，points 为每个二维码的角点
    function  DetectAndDecode(img: OcvMat; texts: OcvStringVector; points: OcvMatVector): Integer; virtual; cdecl; abstract;
    procedure SetScaleFactor(v: Double); virtual; cdecl; abstract;
    function  GetScaleFactor: Double; virtual; cdecl; abstract;
  end;

function  CreateOcvWeChatQRCode(const detectorModel, srModel: PAnsiChar): OcvWeChatQRCode; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvWeChatQRCode';
procedure DestroyOcvWeChatQRCode(p: OcvWeChatQRCode); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvWeChatQRCode';

//==============================================================================
//  freetype 字体渲染模块（支持中文）
//------------------------------------------------------------------------------
//  说明: Delphi 里的 string 需先转 UTF-8，例如
//        PutText(img, cv4d_UTF8('你好'), ...)
//==============================================================================
type
  OcvFreeType2 = class
  public
    procedure LoadFontData(const fontFileName: PAnsiChar; idx: Integer); virtual; cdecl; abstract;
    procedure LoadFontDataFromMemory(buf: PByte; size, idx: Integer); virtual; cdecl; abstract;
    procedure SetSplitNumber(num: Integer); virtual; cdecl; abstract;
    /// thickness < 0 表示填充
    procedure PutText(img: OcvMat; const text: PAnsiChar; orgX, orgY, fontHeight: Integer; color: TOcvScalar; thickness, lineType, bottomLeftOrigin: Integer); virtual; cdecl; abstract;
    procedure GetTextSize(const text: PAnsiChar; fontHeight, thickness: Integer; outSize: POcvSize; baseLine: PInteger); virtual; cdecl; abstract;
  end;

function  CreateOcvFreeType2: OcvFreeType2; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFreeType2';
procedure DestroyOcvFreeType2(p: OcvFreeType2); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFreeType2';


//==============================================================================
//  ximgproc 扩展图像处理模块（OpenCV contrib）
//==============================================================================
type
  /// 快速直线检测（LSD 类算法）
  OcvFastLineDetector = class
  public
    /// lines 输出 Nx4 的 CV_32F（x1, y1, x2, y2）
    procedure Detect(image, lines: OcvMat); virtual; cdecl; abstract;
    procedure DrawSegments(image, lines: OcvMat; drawArrow: Integer; b, g, r: Double; thickness: Integer); virtual; cdecl; abstract;
  end;

  /// 结构化边缘检测（需要 model.yml.gz）
  OcvStructuredEdgeDetection = class
  public
    procedure DetectEdges(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure ComputeOrientation(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure EdgesNms(edgeImage, orientationImage, dst: OcvMat; r, s: Integer; m: Double; isParallel: Integer); virtual; cdecl; abstract;
  end;

  /// Edge Boxes 候选框提取
  OcvEdgeBoxes = class
  public
    procedure GetBoundingBoxes(edgeMap, orientationMap: OcvMat; boxes: OcvRectVector; scores: OcvFloatVector); virtual; cdecl; abstract;
    procedure SetMaxBoxes(v: Integer); virtual; cdecl; abstract;
    function  GetMaxBoxes: Integer; virtual; cdecl; abstract;
    procedure SetMinScore(v: Double); virtual; cdecl; abstract;
    procedure SetAlpha(v: Double); virtual; cdecl; abstract;
    procedure SetBeta(v: Double); virtual; cdecl; abstract;
    procedure SetEta(v: Double); virtual; cdecl; abstract;
    procedure SetMinBoxArea(v: Double); virtual; cdecl; abstract;
    procedure SetMaxAspectRatio(v: Double); virtual; cdecl; abstract;
    procedure SetGamma(v: Double); virtual; cdecl; abstract;
  end;

  /// SLIC 超像素分割
  OcvSuperpixelSLIC = class
  public
    function  GetNumberOfSuperpixels: Integer; virtual; cdecl; abstract;
    procedure Iterate(numIterations: Integer); virtual; cdecl; abstract;
    procedure GetLabels(labels: OcvMat); virtual; cdecl; abstract;
    procedure GetLabelContourMask(image: OcvMat; thickLine: Integer); virtual; cdecl; abstract;
    procedure EnforceLabelConnectivity(minElementSize: Integer); virtual; cdecl; abstract;
  end;

  /// 图割分割
  OcvGraphSegmentation = class
  public
    procedure ProcessImage(src, dst: OcvMat); virtual; cdecl; abstract;
    procedure SetSigma(v: Double); virtual; cdecl; abstract;
    function  GetSigma: Double; virtual; cdecl; abstract;
    procedure SetK(v: Double); virtual; cdecl; abstract;
    function  GetK: Double; virtual; cdecl; abstract;
    procedure SetMinSize(v: Integer); virtual; cdecl; abstract;
    function  GetMinSize: Integer; virtual; cdecl; abstract;
  end;

  /// 视差图 WLS 后处理滤波
  OcvDisparityWLSFilter = class
  public
    /// dispRight 可传 nil
    procedure Filter(dispLeft, leftView, dst, dispRight: OcvMat); virtual; cdecl; abstract;
    procedure SetLambda(v: Double); virtual; cdecl; abstract;
    function  GetLambda: Double; virtual; cdecl; abstract;
    procedure SetSigmaColor(v: Double); virtual; cdecl; abstract;
    function  GetSigmaColor: Double; virtual; cdecl; abstract;
    procedure SetLRCthresh(v: Integer); virtual; cdecl; abstract;
    procedure SetDepthDiscontinuityRadius(v: Integer); virtual; cdecl; abstract;
    procedure GetConfidenceMap(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetROI(outRect: POcvRect); virtual; cdecl; abstract;
  end;

//--- 保边滤波 -----------------------------------------------------------

//--- 二值化 / 形态 / 其它 ------------------------------------------------
/// binarizationMethod: XIMPROC_BINARIZATION_NIBLACK / _SAUVOLA / _WOLF / _NICK

//--- 工厂 ---------------------------------------------------------------
function  CreateOcvFastLineDetector(lengthThreshold: Integer; distanceThreshold, cannyTh1, cannyTh2: Double; cannyApertureSize: Integer; doMerge: Integer): OcvFastLineDetector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFastLineDetector';
procedure DestroyOcvFastLineDetector(p: OcvFastLineDetector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFastLineDetector';

function  CreateOcvStructuredEdgeDetection(const model: PAnsiChar): OcvStructuredEdgeDetection; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvStructuredEdgeDetection';
procedure DestroyOcvStructuredEdgeDetection(p: OcvStructuredEdgeDetection); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvStructuredEdgeDetection';

function  CreateOcvEdgeBoxes(alpha, beta, eta, minScore: Double; maxBoxes: Integer; edgeMinMag, edgeMergeThr, clusterMinMag, maxAspectRatio, minBoxArea, gamma: Double): OcvEdgeBoxes; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvEdgeBoxes';
procedure DestroyOcvEdgeBoxes(p: OcvEdgeBoxes); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvEdgeBoxes';

/// algorithm: XIMPROC_SLIC / XIMPROC_SLICO / XIMPROC_MSLIC
function  CreateOcvSuperpixelSLIC(image: OcvMat; algorithm, regionSize: Integer; ruler: Double): OcvSuperpixelSLIC; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSuperpixelSLIC';
procedure DestroyOcvSuperpixelSLIC(p: OcvSuperpixelSLIC); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvSuperpixelSLIC';

function  CreateOcvGraphSegmentation(sigma, k: Double; minSize: Integer): OcvGraphSegmentation; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvGraphSegmentation';
procedure DestroyOcvGraphSegmentation(p: OcvGraphSegmentation); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvGraphSegmentation';

function  CreateOcvDisparityWLSFilter(useConfidence: Integer): OcvDisparityWLSFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDisparityWLSFilter';
procedure DestroyOcvDisparityWLSFilter(p: OcvDisparityWLSFilter); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDisparityWLSFilter';


//==============================================================================
//  tracking 目标跟踪模块
//------------------------------------------------------------------------------
//  用法:
//    tr := CreateOcvTrackerCSRT;
//    tr.Init(frame0, x, y, w, h);
//    while 有帧 do
//      if tr.Update(frame, r) = 1 then 画框(r);
//==============================================================================
type
  /// 目标跟踪器（MIL / KCF / CSRT / DaSiamRPN / Nano / Vit 共用）
  OcvTracker = class
  public
    procedure Init(image: OcvMat; x, y, w, h: Integer); virtual; cdecl; abstract;
    /// 返回 1 表示跟踪成功
    function  Update(image: OcvMat; outRect: POcvRect): Integer; virtual; cdecl; abstract;
    /// 跟踪置信度（部分算法返回 -1）
    function  GetTrackingScore: Single; virtual; cdecl; abstract;
  end;

function  CreateOcvTrackerMIL: OcvTracker; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTrackerMIL';
function  CreateOcvTrackerKCF: OcvTracker; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTrackerKCF';
function  CreateOcvTrackerCSRT: OcvTracker; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTrackerCSRT';
/// 需要 siamrpn_r50 model 与两个 kernel 模型
function  CreateOcvTrackerDaSiamRPN(const model, kernelCls1, kernelR1: PAnsiChar): OcvTracker; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTrackerDaSiamRPN';
function  CreateOcvTrackerNano(const backbone, neckhead: PAnsiChar; backendId, targetId: Integer): OcvTracker; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTrackerNano';
/// 单模型 ViT 跟踪器（推荐，速度快）
function  CreateOcvTrackerVit(const net: PAnsiChar; backendId, targetId: Integer; scoreThreshold: Double): OcvTracker; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTrackerVit';
procedure DestroyOcvTracker(p: OcvTracker); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvTracker';


//==============================================================================
//  saliency 显著性检测模块
//------------------------------------------------------------------------------
//  用法:
//    s := CreateOcvSaliencySpectralResidual;
//    s.ComputeSaliency(img, salMap);        // salMap = CV_8UC1
//    s.ComputeBinaryMap(salMap, binMap);    // 只有 Static 系列支持这步
//==============================================================================
type
  /// 显著性检测器（SpectralResidual / FineGrained / BinWangApr2014 / ObjectnessBING 共用）
  OcvSaliency = class
  public
    /// 输出与输入同尺寸的 CV_8UC1 显著图，返回 1 表示成功
    function  ComputeSaliency(image, saliencyMap: OcvMat): Integer; virtual; cdecl; abstract;
    /// 把显著图二值化（仅 StaticSaliency 子类有实现，其余返回 0）
    function  ComputeBinaryMap(saliencyMap, binaryMap: OcvMat): Integer; virtual; cdecl; abstract;
  end;

/// 频谱残差法，速度快，适合单张静态图
function  CreateOcvSaliencySpectralResidual: OcvSaliency; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSaliencySpectralResidual';
/// 细粒度法，效果更细腻但更慢
function  CreateOcvSaliencyFineGrained: OcvSaliency; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSaliencyFineGrained';
/// 基于运动的方法，需要连续多帧
function  CreateOcvSaliencyBinWangApr2014: OcvSaliency; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSaliencyBinWangApr2014';
/// 目标建议（需要先读 BING 模型，当前版本仅提供默认构造）
function  CreateOcvSaliencyObjectnessBING: OcvSaliency; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSaliencyObjectnessBING';
procedure DestroyOcvSaliency(p: OcvSaliency); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvSaliency';

//==============================================================================
//  plot 曲线绘制模块
//------------------------------------------------------------------------------
//  用法:
//    p := CreateOcvPlot2d(data);        // data: N x 1 的 CV_32F / CV_64F
//    p.SetPlotSize(640, 480);
//    p.SetPlotLineColor(0, 0, 255);     // BGR
//    p.SetShowGrid(1);
//    img := CreateOcvMat(0, 0, CV_8UC3);
//    p.Render(img);
//------------------------------------------------------------------------------
type
  OcvPlot2d = class
  public
    procedure SetMinX(v: Double); virtual; cdecl; abstract;
    procedure SetMinY(v: Double); virtual; cdecl; abstract;
    procedure SetMaxX(v: Double); virtual; cdecl; abstract;
    procedure SetMaxY(v: Double); virtual; cdecl; abstract;
    procedure SetPlotLineWidth(v: Integer); virtual; cdecl; abstract;
    procedure SetNeedPlotLine(v: Integer); virtual; cdecl; abstract;
    /// 颜色都是 (b, g, r)
    procedure SetPlotLineColor(b, g, r: Double); virtual; cdecl; abstract;
    procedure SetPlotBackgroundColor(b, g, r: Double); virtual; cdecl; abstract;
    procedure SetPlotAxisColor(b, g, r: Double); virtual; cdecl; abstract;
    procedure SetPlotGridColor(b, g, r: Double); virtual; cdecl; abstract;
    procedure SetPlotTextColor(b, g, r: Double); virtual; cdecl; abstract;
    procedure SetPlotSize(w, h: Integer); virtual; cdecl; abstract;
    procedure SetShowGrid(v: Integer); virtual; cdecl; abstract;
    procedure SetShowText(v: Integer); virtual; cdecl; abstract;
    procedure SetGridLinesNumber(v: Integer); virtual; cdecl; abstract;
    procedure SetInvertOrientation(v: Integer); virtual; cdecl; abstract;
    procedure SetPointIdxToPrint(v: Integer); virtual; cdecl; abstract;
    /// 结果图为 CV_8UC3
    procedure Render(plotResult: OcvMat); virtual; cdecl; abstract;
  end;

function  CreateOcvPlot2d(data: OcvMat): OcvPlot2d; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPlot2d';
function  CreateOcvPlot2dXY(dataX, dataY: OcvMat): OcvPlot2d; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPlot2dXY';
procedure DestroyOcvPlot2d(q: OcvPlot2d); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvPlot2d';

//==============================================================================
//  line_descriptor 线段特征模块
//------------------------------------------------------------------------------
//  用法:
//    d := CreateOcvLSDDetector;
//    ks := CreateOcvKeyLineVector;
//    d.Detect(gray, ks, 2, 1);       // scale=2 / numOctaves=1
//    for i := 0 to ks.GetCount - 1 do
//      Show(ks.GetData[i].StartPointX, ...);
//==============================================================================
type
  /// 槽位 0-5 与其它容器一致，槽位 6 是 Add
  OcvKeyLineVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: POcvKeyLine; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: POcvKeyLine; count: Integer); virtual; cdecl; abstract;
    procedure Add(const k: TOcvKeyLine); virtual; cdecl; abstract;
  end;

  OcvLSDDetector = class
  public
    /// image 需为 CV_8UC1；scale 常取 2（单尺度）/ 0.8（多尺度），numOctaves 常取 1
    procedure Detect(image: OcvMat; keylines: OcvKeyLineVector; scale, numOctaves: Integer); virtual; cdecl; abstract;
    /// 把线段画回 image
    procedure DrawSegments(image: OcvMat; keylines: OcvKeyLineVector); virtual; cdecl; abstract;
  end;

function  CreateOcvKeyLineVector: OcvKeyLineVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvKeyLineVector';
procedure DestroyOcvKeyLineVector(p: OcvKeyLineVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvKeyLineVector';
function  CreateOcvLSDDetector: OcvLSDDetector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvLSDDetector';
procedure DestroyOcvLSDDetector(p: OcvLSDDetector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvLSDDetector';


//==============================================================================
//  optflow —— 稠密光流 / 运动模板
//==============================================================================
type
  /// 稠密光流（Farneback / SimpleFlow / DeepFlow / SparseToDense / PCAFlow）
  OcvDenseOpticalFlow = class
  public
    /// I0/I1 为 8 位单通道；flow 输出与输入同尺寸的 CV_32FC2（u,v）
    procedure Calc(I0, I1, flow: OcvMat); virtual; cdecl; abstract;
    procedure CollectGarbage; virtual; cdecl; abstract;
  end;

  /// Dual TV-L1（精度高、慢）
  OcvOptFlowTVL1 = class
  public
    procedure Calc(I0, I1, flow: OcvMat); virtual; cdecl; abstract;
    procedure CollectGarbage; virtual; cdecl; abstract;
    function  GetTau: Double; virtual; cdecl; abstract;
    procedure SetTau(v: Double); virtual; cdecl; abstract;
    function  GetLambda: Double; virtual; cdecl; abstract;
    procedure SetLambda(v: Double); virtual; cdecl; abstract;
    function  GetTheta: Double; virtual; cdecl; abstract;
    procedure SetTheta(v: Double); virtual; cdecl; abstract;
    function  GetGamma: Double; virtual; cdecl; abstract;
    procedure SetGamma(v: Double); virtual; cdecl; abstract;
    function  GetScalesNumber: Integer; virtual; cdecl; abstract;
    procedure SetScalesNumber(v: Integer); virtual; cdecl; abstract;
    function  GetWarpingsNumber: Integer; virtual; cdecl; abstract;
    procedure SetWarpingsNumber(v: Integer); virtual; cdecl; abstract;
    function  GetEpsilon: Double; virtual; cdecl; abstract;
    procedure SetEpsilon(v: Double); virtual; cdecl; abstract;
    function  GetInnerIterations: Integer; virtual; cdecl; abstract;
    procedure SetInnerIterations(v: Integer); virtual; cdecl; abstract;
    function  GetOuterIterations: Integer; virtual; cdecl; abstract;
    procedure SetOuterIterations(v: Integer); virtual; cdecl; abstract;
    function  GetUseInitialFlow: Integer; virtual; cdecl; abstract;
    procedure SetUseInitialFlow(v: Integer); virtual; cdecl; abstract;
    function  GetScaleStep: Double; virtual; cdecl; abstract;
    procedure SetScaleStep(v: Double); virtual; cdecl; abstract;
    function  GetMedianFiltering: Integer; virtual; cdecl; abstract;
    procedure SetMedianFiltering(v: Integer); virtual; cdecl; abstract;
  end;

  /// DIS（Dense Inverse Search）—— 速度快，preset 见 DIS_PRESET_*
  OcvOptFlowDIS = class
  public
    procedure Calc(I0, I1, flow: OcvMat); virtual; cdecl; abstract;
    procedure CollectGarbage; virtual; cdecl; abstract;
    function  GetFinestScale: Integer; virtual; cdecl; abstract;
    procedure SetFinestScale(v: Integer); virtual; cdecl; abstract;
    function  GetPatchSize: Integer; virtual; cdecl; abstract;
    procedure SetPatchSize(v: Integer); virtual; cdecl; abstract;
    function  GetPatchStride: Integer; virtual; cdecl; abstract;
    procedure SetPatchStride(v: Integer); virtual; cdecl; abstract;
    function  GetGradientDescentIterations: Integer; virtual; cdecl; abstract;
    procedure SetGradientDescentIterations(v: Integer); virtual; cdecl; abstract;
    function  GetVariationalRefinementIterations: Integer; virtual; cdecl; abstract;
    procedure SetVariationalRefinementIterations(v: Integer); virtual; cdecl; abstract;
    function  GetVariationalRefinementAlpha: Single; virtual; cdecl; abstract;
    procedure SetVariationalRefinementAlpha(v: Single); virtual; cdecl; abstract;
    function  GetVariationalRefinementDelta: Single; virtual; cdecl; abstract;
    procedure SetVariationalRefinementDelta(v: Single); virtual; cdecl; abstract;
    function  GetVariationalRefinementGamma: Single; virtual; cdecl; abstract;
    procedure SetVariationalRefinementGamma(v: Single); virtual; cdecl; abstract;
    function  GetVariationalRefinementEpsilon: Single; virtual; cdecl; abstract;
    procedure SetVariationalRefinementEpsilon(v: Single); virtual; cdecl; abstract;
    function  GetUseMeanNormalization: Integer; virtual; cdecl; abstract;
    procedure SetUseMeanNormalization(v: Integer); virtual; cdecl; abstract;
    function  GetUseSpatialPropagation: Integer; virtual; cdecl; abstract;
    procedure SetUseSpatialPropagation(v: Integer); virtual; cdecl; abstract;
  end;

  /// Variational Refinement（可单独用，也可作为 DIS 的后处理）
  OcvOptFlowVar = class
  public
    procedure Calc(I0, I1, flow: OcvMat); virtual; cdecl; abstract;
    procedure CollectGarbage; virtual; cdecl; abstract;
    /// 输出 u / v 两个单通道 CV_32F
    procedure CalcUV(I0, I1, flowU, flowV: OcvMat); virtual; cdecl; abstract;
    function  GetFixedPointIterations: Integer; virtual; cdecl; abstract;
    procedure SetFixedPointIterations(v: Integer); virtual; cdecl; abstract;
    function  GetSorIterations: Integer; virtual; cdecl; abstract;
    procedure SetSorIterations(v: Integer); virtual; cdecl; abstract;
    function  GetOmega: Single; virtual; cdecl; abstract;
    procedure SetOmega(v: Single); virtual; cdecl; abstract;
    function  GetAlpha: Single; virtual; cdecl; abstract;
    procedure SetAlpha(v: Single); virtual; cdecl; abstract;
    function  GetDelta: Single; virtual; cdecl; abstract;
    procedure SetDelta(v: Single); virtual; cdecl; abstract;
    function  GetGamma: Single; virtual; cdecl; abstract;
    procedure SetGamma(v: Single); virtual; cdecl; abstract;
  end;

  /// Dense RLOF（鲁棒局部光流，插值方式见 INTERP_GEO / INTERP_EPIC / INTERP_RIC）
  OcvOptFlowRLOF = class
  public
    procedure Calc(I0, I1, flow: OcvMat); virtual; cdecl; abstract;
    procedure CollectGarbage; virtual; cdecl; abstract;
    function  GetForwardBackward: Single; virtual; cdecl; abstract;
    procedure SetForwardBackward(v: Single); virtual; cdecl; abstract;
    function  GetEPICK: Integer; virtual; cdecl; abstract;
    procedure SetEPICK(v: Integer); virtual; cdecl; abstract;
    function  GetEPICSigma: Single; virtual; cdecl; abstract;
    procedure SetEPICSigma(v: Single); virtual; cdecl; abstract;
    function  GetEPICLambda: Single; virtual; cdecl; abstract;
    procedure SetEPICLambda(v: Single); virtual; cdecl; abstract;
    function  GetFgsLambda: Single; virtual; cdecl; abstract;
    procedure SetFgsLambda(v: Single); virtual; cdecl; abstract;
    function  GetFgsSigma: Single; virtual; cdecl; abstract;
    procedure SetFgsSigma(v: Single); virtual; cdecl; abstract;
    function  GetUsePostProc: Integer; virtual; cdecl; abstract;
    procedure SetUsePostProc(v: Integer); virtual; cdecl; abstract;
    function  GetUseVariationalRefinement: Integer; virtual; cdecl; abstract;
    procedure SetUseVariationalRefinement(v: Integer); virtual; cdecl; abstract;
    function  GetRICSPSize: Integer; virtual; cdecl; abstract;
    procedure SetRICSPSize(v: Integer); virtual; cdecl; abstract;
    function  GetRICSLICType: Integer; virtual; cdecl; abstract;
    procedure SetRICSLICType(v: Integer); virtual; cdecl; abstract;
    procedure GetGridStep(w, h: PInteger); virtual; cdecl; abstract;
    procedure SetGridStep(w, h: Integer); virtual; cdecl; abstract;
  end;

function  CreateOcvOptFlowFarneback(pyrScale: Double; levels, winsize, iterations,
                                    polyN: Integer; polySigma: Double;
                                    flags: Integer): OcvDenseOpticalFlow; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlowFarneback';
function  CreateOcvOptFlowSimpleFlow: OcvDenseOpticalFlow; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlowSimpleFlow';
function  CreateOcvOptFlowDeepFlow: OcvDenseOpticalFlow; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlowDeepFlow';
function  CreateOcvOptFlowSparseToDense: OcvDenseOpticalFlow; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlowSparseToDense';
function  CreateOcvOptFlowPCAFlow: OcvDenseOpticalFlow; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlowPCAFlow';
function  CreateOcvOptFlowTVL1: OcvOptFlowTVL1; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlowTVL1';
function  CreateOcvOptFlowDIS(preset: Integer): OcvOptFlowDIS; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlowDIS';
function  CreateOcvOptFlowVar: OcvOptFlowVar; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlowVar';
function  CreateOcvOptFlowRLOF(forwardBackward: Single; gridStepX, gridStepY: Integer): OcvOptFlowRLOF; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOptFlowRLOF';

procedure DestroyOcvDenseOpticalFlow(p: OcvDenseOpticalFlow); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvDenseOpticalFlow';
procedure DestroyOcvOptFlowTVL1(p: OcvOptFlowTVL1); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvOptFlowTVL1';
procedure DestroyOcvOptFlowDIS(p: OcvOptFlowDIS); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvOptFlowDIS';
procedure DestroyOcvOptFlowVar(p: OcvOptFlowVar); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvOptFlowVar';
procedure DestroyOcvOptFlowRLOF(p: OcvOptFlowRLOF); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvOptFlowRLOF';

/// SimpleFlow 简版（只给层数 / 平均块大小 / 最大位移）
/// SimpleFlow 完整参数版
/// PyrLK 稀疏匹配 + 局部仿射插值的稠密光流

/// .flo 读写（失败时 Read 返回 nil、Write 返回 0）

/// 运动模板：mhi 用 CV_32F，silhouette 用 CV_8U
/// 返回运动块数量，boundingRects 输出各块外接矩形




//==============================================================================
//  text —— 文字检测 / OCR
//------------------------------------------------------------------------------
//  运行期数据（本 SDK 未附带，需自备）：
//    · ERFilter      trained_classifierNM1.xml / trained_classifierNM2.xml
//                    （opencv_extra/testdata/text 下）
//    · OCRTesseract  tessdata/*.traineddata
//    · TextDetectorCNN  textbox.prototxt + textbox.caffemodel
//  文件缺失时工厂返回 nil，可用 Core_GetLastError 取错误信息。
//==============================================================================
type
  /// Extremal Region 文字候选区检测器（只暴露矩形，ERStat 树不出 DLL）
  OcvERFilter = class
  public
    /// 在 image 上运行检测；rects 输出候选区矩形。返回区域数量，出错 -1
    function  RunToRects(image: OcvMat; rects: OcvRectVector): Integer; virtual; cdecl; abstract;
    procedure SetThresholdDelta(v: Integer); virtual; cdecl; abstract;
    procedure SetMinArea(v: Single); virtual; cdecl; abstract;
    procedure SetMaxArea(v: Single); virtual; cdecl; abstract;
    procedure SetMinProbability(v: Single); virtual; cdecl; abstract;
    procedure SetMinProbabilityDiff(v: Single); virtual; cdecl; abstract;
    /// 非 0 开、0 关
    procedure SetNonMaxSuppression(v: Integer); virtual; cdecl; abstract;
    function  GetNumRejected: Integer; virtual; cdecl; abstract;
  end;

  /// Tesseract OCR
  OcvOCRTesseract = class
  public
    /// 整图识别，返回 UTF-8 文本；结果在下一次调用前有效，请立即复制
    /// componentLevel：OCR_LEVEL_WORD / OCR_LEVEL_TEXTLINE
    function  Run(image: OcvMat; componentLevel: Integer): PAnsiChar; virtual; cdecl; abstract;
    /// 逐词识别：rects / texts / confidences 可为 nil，按需输出
    function  RunEx(image: OcvMat; rects: OcvRectVector;
                    texts: OcvStringVector; confidences: OcvFloatVector;
                    componentLevel: Integer): PAnsiChar; virtual; cdecl; abstract;
    /// 白名单，如 '0123456789'；空串表示取消限制
    procedure SetWhiteList(chars: PAnsiChar); virtual; cdecl; abstract;
  end;

  /// CNN 文本框检测（TextBoxes）
  OcvTextDetectorCNN = class
  public
    /// 返回检测到的文本框数量，出错 -1
    function  Detect(image: OcvMat; boxes: OcvRectVector;
                     confidences: OcvFloatVector): Integer; virtual; cdecl; abstract;
  end;

//------------------------------------------------------------------------------
//  ERFilter 工厂
//------------------------------------------------------------------------------
/// classifierFile: trained_classifierNM1.xml
function  CreateOcvERFilterNM1(classifierFile: PAnsiChar;
                               thresholdDelta: Integer;
                               minArea, maxArea, minProbability: Single;
                               nonMaxSuppression: Integer;
                               minProbabilityDiff: Single): OcvERFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvERFilterNM1';
/// classifierFile: trained_classifierNM2.xml
function  CreateOcvERFilterNM2(classifierFile: PAnsiChar;
                               minProbability: Single): OcvERFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvERFilterNM2';
procedure DestroyOcvERFilter(p: OcvERFilter); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvERFilter';

/// 生成 ER 候选通道（通常 3 张单通道图）。mode: ERFILTER_NM_RGBLGrad / ERFILTER_NM_IHSGrad

//------------------------------------------------------------------------------
//  OCR 工厂
//------------------------------------------------------------------------------
/// datapath: tessdata 目录；language: 'eng' / 'chi_sim' / 'eng+chi_sim'
/// oem: 3 = OEM_DEFAULT；psm: 3 = PSM_AUTO, 6 = PSM_SINGLE_BLOCK, 7 = PSM_SINGLE_LINE
function  CreateOcvOCRTesseract(datapath, language, charWhitelist: PAnsiChar;
                                oem, psm: Integer): OcvOCRTesseract; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOCRTesseract';
procedure DestroyOcvOCRTesseract(p: OcvOCRTesseract); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvOCRTesseract';

//------------------------------------------------------------------------------
//  CNN 文本框检测工厂
//------------------------------------------------------------------------------
function  CreateOcvTextDetectorCNN(modelArch, modelWeights: PAnsiChar): OcvTextDetectorCNN; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTextDetectorCNN';
procedure DestroyOcvTextDetectorCNN(p: OcvTextDetectorCNN); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvTextDetectorCNN';




//==============================================================================
//  stitching —— 图像拼接（全景 / 扫描件）
//------------------------------------------------------------------------------
//  典型用法：
//    st := CreateOcvStitcher(STITCHER_PANORAMA);
//    st.SetRegistrationResol(0.6);
//    if st.Stitch(imgs, pano) = STITCHER_OK then pano.SaveToFile(...);
//
//  三段式（需要自己看相机参数时）：
//    st.EstimateTransform(imgs, nil);
//    st.ComposePanorama(pano);
//==============================================================================
type
  /// 拼接器（cv::Stitcher）
  OcvStitcher = class
  public
    // ---- 分辨率 / 阈值 ----
    function  GetRegistrationResol: Double; virtual; cdecl; abstract;
    /// 特征配准分辨率（百万像素），默认 0.6
    procedure SetRegistrationResol(v: Double); virtual; cdecl; abstract;
    function  GetSeamEstimationResol: Double; virtual; cdecl; abstract;
    /// 接缝查找分辨率，默认 0.1
    procedure SetSeamEstimationResol(v: Double); virtual; cdecl; abstract;
    function  GetCompositingResol: Double; virtual; cdecl; abstract;
    /// 合成分辨率；ORIG_RESOL(-1) 表示保持原分辨率
    procedure SetCompositingResol(v: Double); virtual; cdecl; abstract;
    function  GetPanoConfidenceThresh: Double; virtual; cdecl; abstract;
    /// 全景置信度阈值，默认 1.0
    procedure SetPanoConfidenceThresh(v: Double); virtual; cdecl; abstract;

    /// 波形校正：非 0 开、0 关
    function  GetWaveCorrection: Integer; virtual; cdecl; abstract;
    procedure SetWaveCorrection(v: Integer); virtual; cdecl; abstract;

    /// INTER_LINEAR(1) / INTER_NEAREST(0) / INTER_CUBIC(2)
    function  GetInterpolationFlags: Integer; virtual; cdecl; abstract;
    procedure SetInterpolationFlags(v: Integer); virtual; cdecl; abstract;

    // ---- 三段式流程 ----
    /// masks 可为 nil；返回 STITCHER_OK / ERR_*
    function  EstimateTransform(images: OcvMatVector; masks: OcvMatVector): Integer; virtual; cdecl; abstract;
    function  ComposePanorama(pano: OcvMat): Integer; virtual; cdecl; abstract;

    // ---- 一步完成 ----
    function  Stitch(images: OcvMatVector; pano: OcvMat): Integer; virtual; cdecl; abstract;
    function  StitchWithMasks(images: OcvMatVector; masks: OcvMatVector; pano: OcvMat): Integer; virtual; cdecl; abstract;

    // ---- 结果 ----
    /// 每张图所属的全景分组编号
    function  GetComponents(dst: OcvIntVector): Integer; virtual; cdecl; abstract;
    function  GetWorkScale: Double; virtual; cdecl; abstract;
    function  GetCameraCount: Integer; virtual; cdecl; abstract;
    function  GetCameraFocal(index: Integer): Double; virtual; cdecl; abstract;
    function  GetCameraAspect(index: Integer): Double; virtual; cdecl; abstract;
    function  GetCameraPPX(index: Integer): Double; virtual; cdecl; abstract;
    function  GetCameraPPY(index: Integer): Double; virtual; cdecl; abstract;
    /// 3x3 CV_64F 旋转矩阵
    procedure GetCameraR(index: Integer; dst: OcvMat); virtual; cdecl; abstract;
    /// 3x1 CV_64F 平移向量
    procedure GetCameraT(index: Integer; dst: OcvMat); virtual; cdecl; abstract;
    /// 3x3 内参 K
    procedure GetCameraK(index: Integer; dst: OcvMat); virtual; cdecl; abstract;
  end;

/// mode: STITCHER_PANORAMA / STITCHER_SCANS
function  CreateOcvStitcher(mode: Integer): OcvStitcher; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvStitcher';
procedure DestroyOcvStitcher(p: OcvStitcher); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvStitcher';




//==============================================================================
//  shape —— 形状距离 / 形状变换
//------------------------------------------------------------------------------
//  形状用轮廓表示：与 ImgProc_FindContours 输出一致（Nx1 CV_32SC2）。
//    d := CreateOcvHausdorffDistanceExtractor(NORM_L2, 0.6);
//    Score := d.ComputeDistance(contour1, contour2);
//==============================================================================
type
  /// 形状变换基类（TPS / Affine）
  OcvShapeTransformer = class
  public
    /// matches 用 Features 模块的匹配结果（OcvDMatchVector），不能为 nil
    procedure EstimateTransformation(transformingShape, targetShape: OcvMat;
                                     matches: OcvDMatchVector); virtual; cdecl; abstract;
    /// 对点集（1xN CV_32FC2）施加变换；output 需预先按同样尺寸创建，返回平均误差
    function  ApplyTransformation(input, output: OcvMat): Single; virtual; cdecl; abstract;
    /// 对整幅图像做形变；borderMode 见 BORDER_*，颜色用 4 个分量给出
    procedure WarpImage(transformingImage: OcvMat; output: OcvMat;
                        flags, borderMode: Integer;
                        borderV0, borderV1, borderV2, borderV3: Double); virtual; cdecl; abstract;
  end;

  /// 薄板样条（TPS，最常用的非刚性变换）
  OcvThinPlateSplineShapeTransformer = class(OcvShapeTransformer)
  public
    function  GetRegularizationParameter: Double; virtual; cdecl; abstract;
    procedure SetRegularizationParameter(beta: Double); virtual; cdecl; abstract;
  end;

  /// 仿射变换
  OcvAffineTransformer = class(OcvShapeTransformer)
  public
    function  GetFullAffine: Integer; virtual; cdecl; abstract;
    /// 非 0 = 完整 6 自由度仿射；0 = 仅相似变换
    procedure SetFullAffine(v: Integer); virtual; cdecl; abstract;
  end;

  /// 直方图代价矩阵基类
  OcvHistogramCostExtractor = class
  public
    /// descriptors1: Nx1 CV_32F；costMatrix 输出 NxM CV_32F
    procedure BuildCostMatrix(descriptors1, descriptors2, costMatrix: OcvMat); virtual; cdecl; abstract;
    procedure SetNDummies(v: Integer); virtual; cdecl; abstract;
    function  GetNDummies: Integer; virtual; cdecl; abstract;
    procedure SetDefaultCost(v: Single); virtual; cdecl; abstract;
    function  GetDefaultCost: Single; virtual; cdecl; abstract;
  end;

  /// L1/L2 归一化代价
  OcvNormHistogramCostExtractor = class(OcvHistogramCostExtractor)
  public
    procedure SetNormFlag(v: Integer); virtual; cdecl; abstract;
    function  GetNormFlag: Integer; virtual; cdecl; abstract;
  end;

  /// EMD 代价
  OcvEMDHistogramCostExtractor = class(OcvHistogramCostExtractor)
  public
    procedure SetNormFlag(v: Integer); virtual; cdecl; abstract;
    function  GetNormFlag: Integer; virtual; cdecl; abstract;
  end;

  /// Chi 代价（无额外参数）
  OcvChiHistogramCostExtractor = class(OcvHistogramCostExtractor)
  end;

  /// EMD-L1 代价（无额外参数）
  OcvEMDL1HistogramCostExtractor = class(OcvHistogramCostExtractor)
  end;

  /// 形状距离基类
  OcvShapeDistanceExtractor = class
  public
    /// 两个轮廓（Nx1 CV_32SC2）之间的距离，出错返回 -1
    function  ComputeDistance(contour1, contour2: OcvMat): Single; virtual; cdecl; abstract;
  end;

  /// Shape Context 形状距离（对形变较稳健，稍有平移/旋转不敏感）
  OcvShapeContextDistanceExtractor = class(OcvShapeDistanceExtractor)
  public
    procedure SetAngularBins(v: Integer); virtual; cdecl; abstract;
    function  GetAngularBins: Integer; virtual; cdecl; abstract;
    procedure SetRadialBins(v: Integer); virtual; cdecl; abstract;
    function  GetRadialBins: Integer; virtual; cdecl; abstract;
    procedure SetInnerRadius(v: Single); virtual; cdecl; abstract;
    function  GetInnerRadius: Single; virtual; cdecl; abstract;
    procedure SetOuterRadius(v: Single); virtual; cdecl; abstract;
    function  GetOuterRadius: Single; virtual; cdecl; abstract;
    procedure SetRotationInvariant(v: Integer); virtual; cdecl; abstract;
    function  GetRotationInvariant: Integer; virtual; cdecl; abstract;
    procedure SetShapeContextWeight(v: Single); virtual; cdecl; abstract;
    function  GetShapeContextWeight: Single; virtual; cdecl; abstract;
    procedure SetImageAppearanceWeight(v: Single); virtual; cdecl; abstract;
    function  GetImageAppearanceWeight: Single; virtual; cdecl; abstract;
    procedure SetBendingEnergyWeight(v: Single); virtual; cdecl; abstract;
    function  GetBendingEnergyWeight: Single; virtual; cdecl; abstract;
    /// 外观代价需要两张原图（与轮廓一一对应）
    procedure SetImages(image1, image2: OcvMat); virtual; cdecl; abstract;
    procedure GetImages(image1, image2: OcvMat); virtual; cdecl; abstract;
    procedure SetIterations(v: Integer); virtual; cdecl; abstract;
    function  GetIterations: Integer; virtual; cdecl; abstract;
    procedure SetStdDev(v: Single); virtual; cdecl; abstract;
    function  GetStdDev: Single; virtual; cdecl; abstract;
    procedure SetCostExtractor(c: OcvHistogramCostExtractor); virtual; cdecl; abstract;
    procedure SetTransformAlgorithm(t: OcvShapeTransformer); virtual; cdecl; abstract;
  end;

  /// Hausdorff 距离（快，适合粗筛）
  OcvHausdorffDistanceExtractor = class(OcvShapeDistanceExtractor)
  public
    procedure SetDistanceFlag(v: Integer); virtual; cdecl; abstract;
    function  GetDistanceFlag: Integer; virtual; cdecl; abstract;
    /// 分位数，0.6 是比较好的经验值
    procedure SetRankProportion(v: Single); virtual; cdecl; abstract;
    function  GetRankProportion: Single; virtual; cdecl; abstract;
  end;

//------------------------------------------------------------------------------
//  自由函数
//------------------------------------------------------------------------------
/// 两个直方图签名（单列浮点矩阵）之间的 EMD-L1 距离

//------------------------------------------------------------------------------
//  工厂 / 销毁
//------------------------------------------------------------------------------
function  CreateOcvShapeContextDistanceExtractor(nAngularBins, nRadialBins: Integer;
                                                 innerRadius, outerRadius: Single;
                                                 iterations: Integer): OcvShapeContextDistanceExtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvShapeContextDistanceExtractor';
function  CreateOcvHausdorffDistanceExtractor(distanceFlag: Integer;
                                              rankProp: Single): OcvHausdorffDistanceExtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvHausdorffDistanceExtractor';
procedure DestroyOcvShapeDistanceExtractor(p: OcvShapeDistanceExtractor); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvShapeDistanceExtractor';

/// regularizationParameter: 0 = 精确插值
function  CreateOcvThinPlateSplineShapeTransformer(regularizationParameter: Double): OcvThinPlateSplineShapeTransformer; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvThinPlateSplineShapeTransformer';
/// fullAffine: 非 0 = 完整仿射，0 = 相似变换
function  CreateOcvAffineTransformer(fullAffine: Integer): OcvAffineTransformer; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvAffineTransformer';
procedure DestroyOcvShapeTransformer(p: OcvShapeTransformer); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvShapeTransformer';

/// flag 取 DIST_L1 / DIST_L2
function  CreateOcvNormHistogramCostExtractor(flag, nDummies: Integer;
                                              defaultCost: Single): OcvNormHistogramCostExtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvNormHistogramCostExtractor';
function  CreateOcvEMDHistogramCostExtractor(flag, nDummies: Integer;
                                             defaultCost: Single): OcvEMDHistogramCostExtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvEMDHistogramCostExtractor';
function  CreateOcvChiHistogramCostExtractor(nDummies: Integer;
                                             defaultCost: Single): OcvChiHistogramCostExtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvChiHistogramCostExtractor';
function  CreateOcvEMDL1HistogramCostExtractor(nDummies: Integer;
                                               defaultCost: Single): OcvEMDL1HistogramCostExtractor; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvEMDL1HistogramCostExtractor';
procedure DestroyOcvHistogramCostExtractor(p: OcvHistogramCostExtractor); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvHistogramCostExtractor';




//==============================================================================
//  rgbd —— LINE-MOD 模板匹配
//------------------------------------------------------------------------------
//  典型流程：
//    1. mods := CreateOcvModalityVector;  mods.AddModality(CreateOcvColorGradient(...));
//    2. ts := CreateOcvIntVector;         ts.Add(5); ts.Add(8);
//    3. det := CreateOcvLinemodDetector(mods, ts);      // det 内部只拷贝 Ptr，不接管 mods
//    4. det.AddTemplate(sources, 'cls', mask, bbox);    // sources 是各 modality 一张图
//    5. det.Match(sources, 80.0, matches, nil, nil);
//
//  Modality 参数用参数袋访问（id 见 cvtype.pas 的 LINEMOD_CG_* / LINEMOD_DN_*）：
//    ColorGradient : 0 weak_threshold  1 num_features  2 strong_threshold
//    DepthNormal   : 0 distance_threshold  1 difference_threshold
//                    2 num_features       3 extract_threshold
//==============================================================================
type


  /// LINE-MOD 匹配结果容器（按相似度降序，OpenCV 已排好）
  OcvMatchVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure AddMatch(x, y: Integer; similarity: Single;
                       classId: PAnsiChar; templateId: Integer); virtual; cdecl; abstract;
    /// classId 指向容器内部字符串，容器不修改则有效；使用前请复制
    procedure GetAt(index: Integer; var dst: TOcvLinemodMatch); virtual; cdecl; abstract;
  end;

  /// 模态（ColorGradient / DepthNormal）统一壳
  OcvModality = class
  public
    /// 'ColorGradient' / 'DepthNormal'
    function  Name: PAnsiChar; virtual; cdecl; abstract;
    function  GetD(id: Integer): Double; virtual; cdecl; abstract;
    procedure SetD(id: Integer; v: Double); virtual; cdecl; abstract;
    function  GetI(id: Integer): Integer; virtual; cdecl; abstract;
    procedure SetI(id: Integer; v: Integer); virtual; cdecl; abstract;
  end;

  /// Modality 容器（Detector 构造参数）。接管元素所有权。
  OcvModalityVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: Pointer; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: Pointer; count: Integer); virtual; cdecl; abstract;
    procedure AddModality(m: OcvModality); virtual; cdecl; abstract;
  end;

  /// LINE-MOD 检测器
  OcvLinemodDetector = class
  public
    /// sources 为每个 modality 一张图；threshold 是 0..100 的相似度百分比
    /// classIds 为 nil 表示搜索所有类别；quantized 为 nil 表示不返回量化图
    procedure Match(sources: OcvMatVector; threshold: Single;
                    matches: OcvMatchVector; classIds: OcvStringVector;
                    quantized: OcvMatVector); virtual; cdecl; abstract;
    /// 训练模板，返回模板编号；失败 -1
    function  AddTemplate(sources: OcvMatVector; classId: PAnsiChar;
                          mask: OcvMat; var bbox: TOcvRect): Integer; virtual; cdecl; abstract;
    function  AddSyntheticTemplate(templates: OcvTemplateVector;
                                   classId: PAnsiChar): Integer; virtual; cdecl; abstract;
    function  GetT(pyramidLevel: Integer): Integer; virtual; cdecl; abstract;
    function  PyramidLevels: Integer; virtual; cdecl; abstract;
    function  NumTemplates: Integer; virtual; cdecl; abstract;
    function  NumTemplatesOf(classId: PAnsiChar): Integer; virtual; cdecl; abstract;
    function  NumClasses: Integer; virtual; cdecl; abstract;
    procedure ClassIds(dst: OcvStringVector); virtual; cdecl; abstract;
    procedure GetTemplates(classId: PAnsiChar; templateId: Integer;
                           dst: OcvTemplateVector); virtual; cdecl; abstract;
    /// format 形如 'templates_%s.yml.gz'，%s 会被 class_id 替换
    function  ReadClasses(classIds: OcvStringVector; format: PAnsiChar): Integer; virtual; cdecl; abstract;
    function  WriteClasses(format: PAnsiChar): Integer; virtual; cdecl; abstract;
  end;

//------------------------------------------------------------------------------
//  工厂
//------------------------------------------------------------------------------
function  CreateOcvFeatureVector: OcvFeatureVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFeatureVector';
procedure DestroyOcvFeatureVector(p: OcvFeatureVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFeatureVector';

function  CreateOcvTemplateVector: OcvTemplateVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTemplateVector';
procedure DestroyOcvTemplateVector(p: OcvTemplateVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvTemplateVector';

function  CreateOcvMatchVector: OcvMatchVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvMatchVector';
procedure DestroyOcvMatchVector(p: OcvMatchVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMatchVector';

function  CreateOcvModalityVector: OcvModalityVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvModalityVector';
procedure DestroyOcvModalityVector(p: OcvModalityVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvModalityVector';

/// modalityType: 'ColorGradient' / 'DepthNormal'
function  CreateOcvModality(modalityType: PAnsiChar): OcvModality; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvModality';
function  CreateOcvColorGradient(weakThreshold: Double; numFeatures: Integer;
                                 strongThreshold: Double): OcvModality; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvColorGradient';
function  CreateOcvDepthNormal(distanceThreshold, differenceThreshold,
                               numFeatures, extractThreshold: Integer): OcvModality; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvDepthNormal';
procedure DestroyOcvModality(p: OcvModality); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvModality';

/// modalities / tPyramid 为空时得到空检测器（留给 ReadClasses 用）
function  CreateOcvLinemodDetector(modalities: OcvModalityVector;
                                   tPyramid: OcvIntVector): OcvLinemodDetector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvLinemodDetector';
procedure DestroyOcvLinemodDetector(p: OcvLinemodDetector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvLinemodDetector';

/// 调试：把量化图转成伪彩色
/// 调试：在 img 上画出模板特征点（img 需为彩色）

//==============================================================================
//  quality 图像质量评估（IQA）
//------------------------------------------------------------------------------
//  说明: 所有算法共用一个接口 OcvQuality，具体算法由工厂决定。
//        参考图在创建时固定，之后可以反复对不同图打分。
//  用法:
//    q := CreateOcvQualitySSIM(ref);
//    q.Compute(cmp, @score);          // score: TOcvScalar，逐通道分数
//    q.GetQualityMap(map);            // 部分算法不产生质量图
//==============================================================================
type
  OcvQuality = class
  public
    /// 逐通道质量分数写入 result（v0..v3 对应 BGRA 通道，单通道图只看 v0）
    procedure Compute(img: OcvMat; result: POcvScalar); virtual; cdecl; abstract;
    /// 计算过程中产生的质量图（算法不支持时为空 Mat）
    procedure GetQualityMap(dst: OcvMat); virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    /// 1 = 没有参考图（或已 Clear），0 = 有参考图
    function  IsEmpty: Integer; virtual; cdecl; abstract;
    /// 仅 PSNR 有效，其它算法忽略
    procedure SetMaxPixelValue(v: Double); virtual; cdecl; abstract;
    /// 仅 PSNR 有效，其它算法返回 0
    function  GetMaxPixelValue: Double; virtual; cdecl; abstract;
  end;

/// 结构相似度（1 最好）
function  CreateOcvQualitySSIM(ref: OcvMat): OcvQuality; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvQualitySSIM';
/// 峰值信噪比（越大越好）；8 位图 maxPixelValue 取 255
function  CreateOcvQualityPSNR(ref: OcvMat; maxPixelValue: Double): OcvQuality; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvQualityPSNR';
/// 均方误差（0 最好）
function  CreateOcvQualityMSE(ref: OcvMat): OcvQuality; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvQualityMSE';
/// 梯度幅度相似度偏差（1 最好）
function  CreateOcvQualityGMSD(ref: OcvMat): OcvQuality; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvQualityGMSD';
/// 无参考质量评价，需要 BRISQUE 的模型与归一化范围文件（opencv_extra 的 brisque 目录）
function  CreateOcvQualityBRISQUE(const modelPath, rangePath: PAnsiChar): OcvQuality; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvQualityBRISQUE';
procedure DestroyOcvQuality(p: OcvQuality); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvQuality';

//==============================================================================
//  signal 信号处理
//------------------------------------------------------------------------------
//  说明: 目前只有重采样（三次插值 + Kaiser 窗 FIR 滤波），效果类似
//        scipy.signal.resample。这是无状态纯函数，按 C 风格导出。
//==============================================================================
/// 输入/输出为 1 通道一维信号（N×1 或 1×N）
procedure Signal_ResampleSignal(input, output: OcvMat; inFreq, outFreq: Integer); cdecl; external c_strOpenCV4DelphiDllName name 'Signal_ResampleSignal';

//==============================================================================
//  alphamat 抠像（alpha matte）
//------------------------------------------------------------------------------
//  说明: 用信息流方法求解 alpha 蒙版，需要三值图（trimap）。
//        image: CV_8UC3；tmap: CV_8UC1（0 背景 / 128 未知 / 255 前景）
//        result: CV_8UC1 alpha 蒙版
//==============================================================================
procedure Alphamat_InfoFlow(image, tmap, result: OcvMat); cdecl; external c_strOpenCV4DelphiDllName name 'Alphamat_InfoFlow';

//==============================================================================
//  hfs 层次化特征选择分割
//------------------------------------------------------------------------------
//  说明: 先 SLIC 超像素，再用 EGB 两阶段合并。构造时固定宽高，
//        之后只能处理同尺寸图像。
//  用法:
//    seg := CreateOcvHfsSegmentDefault(h, w);
//    seg.PerformSegmentCpu(src, dst, False);   // False=CV_16U 索引图
//==============================================================================
type
  OcvHfsSegment = class
  public
    procedure SetSegEgbThresholdI(v: Single); virtual; cdecl; abstract;
    function  GetSegEgbThresholdI: Single; virtual; cdecl; abstract;
    procedure SetMinRegionSizeI(v: Integer); virtual; cdecl; abstract;
    function  GetMinRegionSizeI: Integer; virtual; cdecl; abstract;
    procedure SetSegEgbThresholdII(v: Single); virtual; cdecl; abstract;
    function  GetSegEgbThresholdII: Single; virtual; cdecl; abstract;
    procedure SetMinRegionSizeII(v: Integer); virtual; cdecl; abstract;
    function  GetMinRegionSizeII: Integer; virtual; cdecl; abstract;
    procedure SetSpatialWeight(v: Single); virtual; cdecl; abstract;
    function  GetSpatialWeight: Single; virtual; cdecl; abstract;
    procedure SetSlicSpixelSize(v: Integer); virtual; cdecl; abstract;
    function  GetSlicSpixelSize: Integer; virtual; cdecl; abstract;
    procedure SetNumSlicIter(v: Integer); virtual; cdecl; abstract;
    function  GetNumSlicIter: Integer; virtual; cdecl; abstract;
    /// ifDraw=False: 输出 CV_16U 区域索引图；True: 输出着色图
    procedure PerformSegmentGpu(src, dst: OcvMat; ifDraw: LongBool); virtual; cdecl; abstract;
    procedure PerformSegmentCpu(src, dst: OcvMat; ifDraw: LongBool); virtual; cdecl; abstract;
  end;

/// 全参数版本（默认 0.08 / 100 / 0.28 / 200 / 0.6 / 8 / 5）
function  CreateOcvHfsSegment(height, width: Integer;
                              segEgbThresholdI: Single; minRegionSizeI: Integer;
                              segEgbThresholdII: Single; minRegionSizeII: Integer;
                              spatialWeight: Single; slicSpixelSize, numSlicIter: Integer): OcvHfsSegment; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvHfsSegment';
/// 使用全部默认参数的简化工厂
function  CreateOcvHfsSegmentDefault(height, width: Integer): OcvHfsSegment; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvHfsSegmentDefault';
procedure DestroyOcvHfsSegment(p: OcvHfsSegment); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvHfsSegment';

//==============================================================================
//  superres 经典超分辨率（Bilateral TV-L1）
//------------------------------------------------------------------------------
//  说明: 该模块在 OpenCV 5 已标记废弃，官方推荐改用 dnn_superres
//        （见 OcvDnnSuperRes）。此处保留以便移植老代码。
//  用法:
//    src := CreateOcvFrameSourceVideo('in.avi');
//    sr  := CreateOcvSuperResolutionBTVL1();
//    sr.SetScale(4);  sr.SetInput(src);
//    while ... do sr.NextFrame(dst);
//==============================================================================
type
  /// 帧来源
  OcvFrameSource = class
  public
    procedure NextFrame(frame: OcvMat); virtual; cdecl; abstract;
    procedure Reset; virtual; cdecl; abstract;
  end;

  /// BTV-L1 超分
  OcvSuperResolution = class
  public
    procedure SetInput(src: OcvFrameSource); virtual; cdecl; abstract;
    procedure NextFrame(frame: OcvMat); virtual; cdecl; abstract;
    procedure Reset; virtual; cdecl; abstract;
    procedure CollectGarbage; virtual; cdecl; abstract;
    procedure SetScale(v: Integer); virtual; cdecl; abstract;
    function  GetScale: Integer; virtual; cdecl; abstract;
    procedure SetIterations(v: Integer); virtual; cdecl; abstract;
    function  GetIterations: Integer; virtual; cdecl; abstract;
    procedure SetTau(v: Double); virtual; cdecl; abstract;
    function  GetTau: Double; virtual; cdecl; abstract;
    procedure SetLambda(v: Double); virtual; cdecl; abstract;
    function  GetLambda: Double; virtual; cdecl; abstract;
    procedure SetAlpha(v: Double); virtual; cdecl; abstract;
    function  GetAlpha: Double; virtual; cdecl; abstract;
    procedure SetKernelSize(v: Integer); virtual; cdecl; abstract;
    function  GetKernelSize: Integer; virtual; cdecl; abstract;
    procedure SetBlurKernelSize(v: Integer); virtual; cdecl; abstract;
    function  GetBlurKernelSize: Integer; virtual; cdecl; abstract;
    procedure SetBlurSigma(v: Double); virtual; cdecl; abstract;
    function  GetBlurSigma: Double; virtual; cdecl; abstract;
    procedure SetTemporalAreaRadius(v: Integer); virtual; cdecl; abstract;
    function  GetTemporalAreaRadius: Integer; virtual; cdecl; abstract;
  end;

function  CreateOcvFrameSourceEmpty: OcvFrameSource; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFrameSourceEmpty';
function  CreateOcvFrameSourceVideo(const fileName: PAnsiChar): OcvFrameSource; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFrameSourceVideo';
function  CreateOcvFrameSourceCamera(deviceId: Integer): OcvFrameSource; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvFrameSourceCamera';
procedure DestroyOcvFrameSource(p: OcvFrameSource); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvFrameSource';

function  CreateOcvSuperResolutionBTVL1: OcvSuperResolution; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSuperResolutionBTVL1';
procedure DestroyOcvSuperResolution(p: OcvSuperResolution); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvSuperResolution';


//==============================================================================
//  reg 图像配准（直接法对齐）
//------------------------------------------------------------------------------
//  说明: 用像素灰度直接求解两幅图之间的参数变换。
//          Map    —— 变换本身（Shift 平移 / Affine 仿射 / Projec 投影）
//          Mapper —— 求解算法（GradShift/Euclid/Similar/Affine/Proj + Pyramid 多分辨率）
//  用法:
//    m := CreateOcvRegMapperPyramid(CreateOcvRegMapperEuclid());
//    r := CreateOcvRegMapAffine();
//    m.Calculate(img1, img2, nil, r);
//    r.Warp(img1, warped);
//==============================================================================
type
  OcvRegMap = class
  public
    /// img2(x) = img1(T^-1(x))，把 img1 变换到 img2 的坐标系
    procedure Warp(img1, img2: OcvMat); virtual; cdecl; abstract;
    /// img2(x) = img1(T(x))，等价于用正向变换采样
    procedure InverseWarp(img1, img2: OcvMat); virtual; cdecl; abstract;
    /// 求逆变换写入 dst（dst 先用某个工厂创建，类型随意，会被替换为正确的逆映射）
    procedure InverseMapTo(dst: OcvRegMap); virtual; cdecl; abstract;
    /// 复合：先当前变换，再 other
    procedure Compose(other: OcvRegMap); virtual; cdecl; abstract;
    procedure Scale(factor: Double); virtual; cdecl; abstract;
    /// 0=Shift  1=Affine  2=Projec  -1=未知/空
    function  GetMapType: Integer; virtual; cdecl; abstract;
    /// MapShift 专用：2x1 CV_64F 平移向量
    procedure GetShift(dst: OcvMat); virtual; cdecl; abstract;
    /// MapAffine 专用：2x3 CV_64F [线性部分 | 平移]
    procedure GetAffine(dst: OcvMat); virtual; cdecl; abstract;
    procedure SetAffine(aff: OcvMat); virtual; cdecl; abstract;
    /// MapAffine 专用：2x2 线性部分
    procedure GetLinTr(dst: OcvMat); virtual; cdecl; abstract;
    /// MapProjec 专用：3x3 CV_64F 投影矩阵
    procedure GetProjTr(dst: OcvMat); virtual; cdecl; abstract;
    procedure SetProjTr(prj: OcvMat); virtual; cdecl; abstract;
    /// MapProjec 专用：归一化到 h33=1
    procedure Normalize; virtual; cdecl; abstract;
  end;

  OcvRegMapper = class
  public
    /// 求解 img1 -> img2；init 可为 nil；结果写入 result（必须已创建）
    procedure Calculate(img1, img2: OcvMat; init, result: OcvRegMap); virtual; cdecl; abstract;
    /// 该 Mapper 对应的单位变换
    procedure GetMap(dst: OcvRegMap); virtual; cdecl; abstract;
  end;

function  CreateOcvRegMapShift: OcvRegMap; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapShift';
function  CreateOcvRegMapShiftFrom(shift: OcvMat): OcvRegMap; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapShiftFrom';
function  CreateOcvRegMapAffine: OcvRegMap; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapAffine';
function  CreateOcvRegMapAffineFrom(linTr, shift: OcvMat): OcvRegMap; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapAffineFrom';
function  CreateOcvRegMapProjec: OcvRegMap; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapProjec';
function  CreateOcvRegMapProjecFrom(projTr: OcvMat): OcvRegMap; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapProjecFrom';
procedure DestroyOcvRegMap(p: OcvRegMap); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvRegMap';

function  CreateOcvRegMapperShift: OcvRegMapper; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapperShift';
function  CreateOcvRegMapperEuclid: OcvRegMapper; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapperEuclid';
function  CreateOcvRegMapperSimilar: OcvRegMapper; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapperSimilar';
function  CreateOcvRegMapperAffine: OcvRegMapper; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapperAffine';
function  CreateOcvRegMapperProj: OcvRegMapper; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapperProj';
/// 多分辨率包装：内部取 base 的 1/2 金字塔逐级细化
function  CreateOcvRegMapperPyramid(base: OcvRegMapper): OcvRegMapper; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegMapperPyramid';
procedure DestroyOcvRegMapper(p: OcvRegMapper); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvRegMapper';

//==============================================================================
//  surface_matching 三维表面匹配（PPF 粗匹配 + ICP 精配准）
//------------------------------------------------------------------------------
//  说明: 点云统一是 Nx6 的 CV_32F，每行 x y z nx ny nz（坐标 + 法向）。
//  用法:
//    det := CreateOcvPPF3DDetector(0.025, 0.05, 30);
//    det.TrainModel(modelPC);
//    det.Match(scenePC, poses, 0.2, 0.03);
//==============================================================================
type
  /// 一个位姿：4x4 齐次矩阵 + 投票/残差信息
  OcvPose3D = class
  public
    function  GetAlpha: Double; virtual; cdecl; abstract;
    procedure SetAlpha(v: Double); virtual; cdecl; abstract;
    function  GetResidual: Double; virtual; cdecl; abstract;
    procedure SetResidual(v: Double); virtual; cdecl; abstract;
    function  GetAngle: Double; virtual; cdecl; abstract;
    function  GetModelIndex: Integer; virtual; cdecl; abstract;
    procedure SetModelIndex(v: Integer); virtual; cdecl; abstract;
    function  GetNumVotes: Integer; virtual; cdecl; abstract;
    /// 4x4 CV_64F
    procedure GetPose(dst: OcvMat); virtual; cdecl; abstract;
    procedure SetPose(src: OcvMat); virtual; cdecl; abstract;
    procedure UpdatePose(src: OcvMat); virtual; cdecl; abstract;
    /// 左乘增量变换
    procedure AppendPose(inc: OcvMat); virtual; cdecl; abstract;
    /// 3x1 CV_64F
    procedure GetTranslation(dst: OcvMat); virtual; cdecl; abstract;
    /// 3x3 CV_64F
    procedure GetRotation(dst: OcvMat); virtual; cdecl; abstract;
    procedure Print; virtual; cdecl; abstract;
  end;

  /// 位姿列表（容器）
  OcvPose3DVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure GetAt(index: Integer; dst: OcvPose3D); virtual; cdecl; abstract;
    procedure Add(src: OcvPose3D); virtual; cdecl; abstract;
  end;

  /// 点对特征（PPF）全局匹配
  OcvPPF3DDetector = class
  public
    /// model: Nx6 CV_32F（xyz + 法向）
    procedure TrainModel(model: OcvMat); virtual; cdecl; abstract;
    /// 结果按投票数从高到低写入 results（会先清空）
    procedure Match(scene: OcvMat; results: OcvPose3DVector;
                    relSceneSampleStep, relSceneDistance: Double); virtual; cdecl; abstract;
    procedure SetSearchParams(positionThreshold, rotationThreshold: Double;
                             useWeightedClustering: LongBool); virtual; cdecl; abstract;
  end;

  /// 迭代最近点精配准
  OcvICP = class
  public
    /// 返回 0 表示成功；residual 与 pose(4x4 CV_64F) 可为 nil 表示不关心
    function  RegisterModelToScene(srcPC, dstPC: OcvMat; residual: PDouble; pose: OcvMat): Integer; virtual; cdecl; abstract;
    /// 带初始位姿的批量版本：poses 既是输入也是输出
    function  RegisterModelToSceneMulti(srcPC, dstPC: OcvMat; poses: OcvPose3DVector): Integer; virtual; cdecl; abstract;
  end;

function  CreateOcvPose3D: OcvPose3D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPose3D';
procedure DestroyOcvPose3D(p: OcvPose3D); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvPose3D';
function  CreateOcvPose3DVector: OcvPose3DVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPose3DVector';
procedure DestroyOcvPose3DVector(p: OcvPose3DVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvPose3DVector';

/// relSamplingStep 常用 0.025；relDistanceStep 常用 0.05；numAngles 常用 30
function  CreateOcvPPF3DDetector(relSamplingStep, relDistanceStep, numAngles: Double): OcvPPF3DDetector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPPF3DDetector';
function  CreateOcvPPF3DDetectorDefault: OcvPPF3DDetector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvPPF3DDetectorDefault';
procedure DestroyOcvPPF3DDetector(p: OcvPPF3DDetector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvPPF3DDetector';

/// 默认：iterations=250, tolerance=0.005, rejectionScale=2.5, numLevels=6
function  CreateOcvICP(iterations: Integer; tolerance, rejectionScale: Single; numLevels: Integer): OcvICP; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvICP';
function  CreateOcvICPDefault: OcvICP; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvICPDefault';
procedure DestroyOcvICP(p: OcvICP); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvICP';


//==============================================================================
//  通用容器：Mat 二维表（std::vector<std::vector<cv::Mat>>）
//------------------------------------------------------------------------------
//  说明: 结构光一类接口需要"多组图案序列"，用它可以表达任意 行x列 的 Mat 表。
//        容器自己持有 Mat 的拷贝头，不需要调用方管理内存。
//==============================================================================
type
  OcvMatGrid = class
  public
    function  GetRows: Integer; virtual; cdecl; abstract;
    function  GetRowCount(row: Integer): Integer; virtual; cdecl; abstract;
    /// 追加一个空行
    procedure AddRow; virtual; cdecl; abstract;
    /// 把 mat 追加到第 row 行末尾
    procedure AddMat(row: Integer; mat: OcvMat); virtual; cdecl; abstract;
    /// 取第 row 行第 index 个 Mat
    procedure GetMat(row, index: Integer; dst: OcvMat); virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
  end;

function  CreateOcvMatGrid: OcvMatGrid; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvMatGrid';
procedure DestroyOcvMatGrid(p: OcvMatGrid); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvMatGrid';

//==============================================================================
//  structured_light 结构光
//------------------------------------------------------------------------------
//  说明: 投影图案生成 + 相机拍摄图案解码。
//        GrayCodePattern  —— 格雷码 + 全黑白图，做阴影掩码，稳定
//        SinusoidalPattern—— 正弦相移（FTP / PSP / FAPS），精度更高
//  用法:
//    gp := CreateOcvGrayCodePattern(1024, 768);
//    grid := CreateOcvMatGrid;
//    gp.Generate(grid);              // grid 只有 1 行，含全部投影图案
//    gp.GetImagesForShadowMasks(blk, wht);
//    gp.Decode(grid, disp, nil, nil, 0);
//==============================================================================
type
  OcvGrayCodePattern = class
  public
    /// 生成全部投影图案（会先清空 grid，结果放在第 0 行）
    function  Generate(grid: OcvMatGrid): Integer; virtual; cdecl; abstract;
    /// 解出视差图 CV_64F；blackImages / whiteImages / 都可为 nil
    function  Decode(patternImages: OcvMatGrid; disparityMap: OcvMat;
                     blackImages, whiteImages: OcvMatGrid; flags: Integer): Integer; virtual; cdecl; abstract;
    /// 投影 1024x768 时通常是 40 张
    function  GetNumberOfPatternImages: Integer; virtual; cdecl; abstract;
    /// 0..255，判别"亮/暗"所需的最小亮度差
    procedure SetWhiteThreshold(v: Integer); virtual; cdecl; abstract;
    /// 0..255，判别阴影掩码用的最小亮度差
    procedure SetBlackThreshold(v: Integer); virtual; cdecl; abstract;
    procedure GetImagesForShadowMasks(blackImage, whiteImage: OcvMat); virtual; cdecl; abstract;
    /// 相机像素 (x,y) 对应的投影仪像素
    function  GetProjPixel(patternImages: OcvMatGrid; x, y: Integer; projPix: POcvPoint): Integer; virtual; cdecl; abstract;
  end;

  OcvSinusoidalPattern = class
  public
    function  Generate(grid: OcvMatGrid): Integer; virtual; cdecl; abstract;
    function  Decode(patternImages: OcvMatGrid; disparityMap: OcvMat;
                     blackImages, whiteImages: OcvMatGrid; flags: Integer): Integer; virtual; cdecl; abstract;
    /// 由多张相移图案算包裹相位 CV_32F
    procedure ComputePhaseMap(patternImages: OcvMatGrid; wrappedPhaseMap, shadowMask, fundamental: OcvMat); virtual; cdecl; abstract;
    /// 解包裹相位；camW/camH 为相机分辨率
    procedure UnwrapPhaseMap(wrappedPhaseMap, unwrappedPhaseMap: OcvMat; camW, camH: Integer; shadowMask: OcvMat); virtual; cdecl; abstract;
    procedure FindProCamMatches(projUnwrappedPhaseMap, camUnwrappedPhaseMap: OcvMat; matches: OcvMatGrid); virtual; cdecl; abstract;
    procedure ComputeDataModulationTerm(patternImages: OcvMatGrid; dataModulationTerm, shadowMask: OcvMat); virtual; cdecl; abstract;
  end;

function  CreateOcvGrayCodePattern(width, height: Integer): OcvGrayCodePattern; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvGrayCodePattern';
procedure DestroyOcvGrayCodePattern(p: OcvGrayCodePattern); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvGrayCodePattern';

/// methodId: 0=FTP  1=PSP  2=FAPS；shiftValue 常用 2*Pi/3
function  CreateOcvSinusoidalPattern(width, height, nbrOfPeriods: Integer;
                                     shiftValue: Single; methodId: Integer;
                                     horizontal: LongBool): OcvSinusoidalPattern; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSinusoidalPattern';
procedure DestroyOcvSinusoidalPattern(p: OcvSinusoidalPattern); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvSinusoidalPattern';

//==============================================================================
//  phase_unwrapping 相位解包裹（直方图法）
//------------------------------------------------------------------------------
//  说明: 把 -Pi..Pi 的包裹相位还原成连续相位，输入输出都是 CV_32FC1。
//==============================================================================
type
  OcvPhaseUnwrapping = class
  public
    procedure UnwrapPhaseMap(wrappedPhaseMap, unwrappedPhaseMap, shadowMask: OcvMat); virtual; cdecl; abstract;
    /// 直方图法专属：可靠性图
    procedure GetInverseReliabilityMap(reliabilityMap: OcvMat); virtual; cdecl; abstract;
  end;

/// histThresh 默认 3*Pi^2；smallBins 默认 10；largeBins 默认 5
function  CreateOcvHistogramPhaseUnwrapping(width, height: Integer; histThresh: Single;
                                            nbrOfSmallBins, nbrOfLargeBins: Integer): OcvPhaseUnwrapping; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvHistogramPhaseUnwrapping';
procedure DestroyOcvPhaseUnwrapping(p: OcvPhaseUnwrapping); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvPhaseUnwrapping';

//==============================================================================
//  rapid 无纹理三维目标跟踪
//------------------------------------------------------------------------------
//  说明: 在模型轮廓上布搜索线、找图像边缘来恢复刚体位姿（rvec/tvec）。
//        rvec / tvec 是 3x1 CV_64F，首帧给个粗略初值即可。
//==============================================================================
type
  OcvRapid = class
  public
    /// 返回成功匹配的搜索线比例 0..1；termcrit 可为 nil 用默认(5 次/1.5px)
    function  Compute(img: OcvMat; num, len: Integer; K, rvec, tvec: OcvMat;
                      termcrit: POcvTermCriteria): Single; virtual; cdecl; abstract;
    procedure ClearState; virtual; cdecl; abstract;
  end;

/// pts3d: Nx3 点；tris: Mx3 CV_32S 三角面片索引
function  CreateOcvRapid(pts3d, tris: OcvMat): OcvRapid; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRapid';
/// OLS 跟踪器：histBins 默认 8，sobelThesh 默认 10
function  CreateOcvRapidOLS(pts3d, tris: OcvMat; histBins, sobelThesh: Integer): OcvRapid; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRapidOLS';
procedure DestroyOcvRapid(p: OcvRapid); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvRapid';

/// 无状态版本；rmsd 可为 nil
function  Rapid_Track(img: OcvMat; num, len: Integer; pts3d, tris, K, rvec, tvec: OcvMat;
                      rmsd: PDouble): Single; cdecl; external c_strOpenCV4DelphiDllName name 'Rapid_Track';

//==============================================================================
//  xobjdetect WaldBoost 目标检测
//------------------------------------------------------------------------------
//  说明: 用正样本裁剪图目录 + 背景图目录训练级联检测器，适合固定视角场景。
//        训练较慢，结果可以用 Save/Load 存成 yml。
//==============================================================================
type
  OcvWBDetector = class
  public
    procedure Train(posSamples, negImgs: PAnsiChar); virtual; cdecl; abstract;
    /// 输出矩形与置信度（两个容器都会先被清空）
    procedure Detect(img: OcvMat; bboxes: OcvRectVector; confidences: OcvDoubleVector); virtual; cdecl; abstract;
    /// 1 = 成功
    function  Load(fileName: PAnsiChar): Integer; virtual; cdecl; abstract;
    function  Save(fileName: PAnsiChar): Integer; virtual; cdecl; abstract;
  end;

function  CreateOcvWBDetector: OcvWBDetector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvWBDetector';
procedure DestroyOcvWBDetector(p: OcvWBDetector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvWBDetector';

//==============================================================================
//  xstereo 准稠密立体匹配
//------------------------------------------------------------------------------
//  说明: QuasiDenseStereo 先用 Shi-Tomasi 角点 + LK 光流得到稀疏匹配种子，
//        再用 ZNCC 相关性把种子向邻域传播成准稠密匹配，最后生成视差图。
//        适合纹理较弱的场景，比 BM/SGBM 慢，但边缘更贴合。
//  用法:
//    q := CreateOcvQuasiDenseStereo(Left.Width, Left.Height, nil);
//    q.Process(Left, Right);
//    q.GetDisparity(Disp);            // CV_32F
//    q.GetMatch(x, y, @pt);           // 左图点 (x,y) 在右图的对应点
//  注意: 输入必须是同尺寸的 CV_8UC1（彩色请先转灰度）。
//==============================================================================
type
  OcvQuasiDenseStereo = class
  public
    /// 主流程：先稀疏种子，再稠密传播
    procedure Process(left, right: OcvMat); virtual; cdecl; abstract;
    /// 左图 (x,y) 在右图的对应点；无匹配时返回 (0,0)
    procedure GetMatch(x, y: Integer; dst: POcvPoint2f); virtual; cdecl; abstract;
    /// 由匹配点生成的视差图（CV_32F，越大越近）
    procedure GetDisparity(dst: OcvMat); virtual; cdecl; abstract;
    /// 读参数文件；1 = 成功，0 = 用默认参数，-1 = 失败
    function  LoadParameters(filepath: PAnsiChar): Integer; virtual; cdecl; abstract;
    function  SaveParameters(filepath: PAnsiChar): Integer; virtual; cdecl; abstract;
    // ---- 常用参数（其余项只能走参数文件）----
    /// 相关窗口大小，默认 5x5
    procedure SetCorrWindowSize(wx, wy: Integer); virtual; cdecl; abstract;
    procedure GetCorrWindowSize(wx, wy: PInteger); virtual; cdecl; abstract;
    /// 相关阈值，越大匹配越严格
    procedure SetCorrelationThreshold(v: Single); virtual; cdecl; abstract;
    function  GetCorrelationThreshold: Single; virtual; cdecl; abstract;
    /// 纹理阈值，低于它的像素不参与传播
    procedure SetTextureThreshold(v: Single); virtual; cdecl; abstract;
    function  GetTextureThreshold: Single; virtual; cdecl; abstract;
    /// LK 光流模板边长，默认 5
    procedure SetLkTemplateSize(v: Integer); virtual; cdecl; abstract;
    function  GetLkTemplateSize: Integer; virtual; cdecl; abstract;
  end;

/// paramFilepath 可传 nil 用默认参数；width/height 必须与实际图像一致
function  CreateOcvQuasiDenseStereo(width, height: Integer; paramFilepath: PAnsiChar): OcvQuasiDenseStereo; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvQuasiDenseStereo';
procedure DestroyOcvQuasiDenseStereo(p: OcvQuasiDenseStereo); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvQuasiDenseStereo';

//------------------------------------------------------------------------------
//  注意: 本 SDK 构建中 xstereo 的 censusTransform / StereoBinaryBM /
//        StereoBinarySGBM 会触发 0xC0000409 直接崩溃进程（输出 Mat 不自动
//        分配，且大多数 kernelSize/type 组合越界），所以不导出，
//        本模块只提供 QuasiDenseStereo。
//------------------------------------------------------------------------------

//==============================================================================
//  ptcloud 三维点云 / RGBD 里程计 / TSDF 体素融合
//------------------------------------------------------------------------------
//  说明: OpenCV 5 新增的 3D 模块，包含三块：
//          RgbdNormals —— 由点图算法向（4 种方法）
//          Odometry    —— 深度/RGBD 里程计，输出 4x4 位姿
//          Volume      —— TSDF / HashTSDF 体素融合 + raycast 出点云
//
//  !! 实测注意事项（本 SDK 构建，务必遵守）:
//     1. RgbdNormals 的输入点图必须是 **CV_32FC4**（x,y,z,1 齐次）；
//        喂 CV_32FC3 会抛 "Input image should have 4 float-point channels"。
//        输出的法向数组同样是 CV_32FC4。
//     2. OdometrySettings.SetCameraMatrix 只接受 **CV_32FC1** 的 3x3；
//        传 CV_64F 会让进程直接崩溃（0xC0000409）。GetCameraMatrix 返回也是 CV_32F。
//     3. Odometry 的深度图单位：CV_16UC1 按毫米解释，CV_32FC1 按 **米** 解释。
//        给 CV_32F 毫米值（例如 800）会算不出结果（compute 返回 0）。
//     4. Odometry 输出 Rt 是 4x4 **CV_64F**，相同两帧对齐结果为单位阵。
//     5. Volume.Raycast 输出 points/normals 是 RaycastWidth x RaycastHeight 的 CV_32FC4。
//
//  用法:
//    st := CreateOcvOdometrySettings;
//    st.SetCameraMatrix(K32);                // 3x3 CV_32F
//    st.SetMinDepth(0.1); st.SetMaxDepth(10);
//    od := CreateOcvOdometry(0, st, 0);      // 0 = 仅深度
//    od.ComputeDepth(d1, d2, Rt);            // d1/d2: CV_32F 米，Rt: 4x4 CV_64F
//==============================================================================
type
  /// 由深度图/点图算法向
  OcvRgbdNormals = class
  public
    /// points: rows x cols x 4 的 **CV_32FC4** 点图（x,y,z,1）；normals 输出同尺寸
    procedure Apply(points, normals: OcvMat); virtual; cdecl; abstract;
    /// 预计算缓存（FALS/LINEMOD 方法内部用）
    procedure Cache; virtual; cdecl; abstract;
    function  GetRows: Integer; virtual; cdecl; abstract;
    procedure SetRows(v: Integer); virtual; cdecl; abstract;
    function  GetCols: Integer; virtual; cdecl; abstract;
    procedure SetCols(v: Integer); virtual; cdecl; abstract;
    /// FALS / LINEMOD 的邻域窗口边长，必须是奇数
    function  GetWindowSize: Integer; virtual; cdecl; abstract;
    procedure SetWindowSize(v: Integer); virtual; cdecl; abstract;
    procedure GetK(dst: OcvMat); virtual; cdecl; abstract;
    procedure SetK(K: OcvMat); virtual; cdecl; abstract;
    /// 0=FALS 1=LINEMOD 2=SRI 3=CROSS_PRODUCT
    function  GetMethod: Integer; virtual; cdecl; abstract;
  end;

  /// 里程计参数袋
  OcvOdometrySettings = class
  public
    /// 3x3 相机内参，**必须设置**；只接受 CV_32F，传 CV_64F 会崩进程！
    procedure SetCameraMatrix(K: OcvMat); virtual; cdecl; abstract;
    procedure GetCameraMatrix(dst: OcvMat); virtual; cdecl; abstract;
    /// 金字塔各层迭代次数，Nx1 CV_32S，例如 [20,10,5]
    procedure SetIterCounts(v: OcvMat); virtual; cdecl; abstract;
    procedure SetMinDepth(v: Single); virtual; cdecl; abstract;
    function  GetMinDepth: Single; virtual; cdecl; abstract;
    procedure SetMaxDepth(v: Single); virtual; cdecl; abstract;
    function  GetMaxDepth: Single; virtual; cdecl; abstract;
    procedure SetMaxDepthDiff(v: Single); virtual; cdecl; abstract;
    function  GetMaxDepthDiff: Single; virtual; cdecl; abstract;
    /// 每帧参与计算的最大像素比例 0..1
    procedure SetMaxPointsPart(v: Single); virtual; cdecl; abstract;
    function  GetMaxPointsPart: Single; virtual; cdecl; abstract;
    procedure SetNormalWinSize(v: Integer); virtual; cdecl; abstract;
    function  GetNormalWinSize: Integer; virtual; cdecl; abstract;
    /// 0=FALS 1=LINEMOD 2=SRI 3=CROSS_PRODUCT
    procedure SetNormalMethod(v: Integer); virtual; cdecl; abstract;
    function  GetNormalMethod: Integer; virtual; cdecl; abstract;
    procedure SetAngleThreshold(v: Single); virtual; cdecl; abstract;
    function  GetAngleThreshold: Single; virtual; cdecl; abstract;
    procedure SetMaxTranslation(v: Single); virtual; cdecl; abstract;
    function  GetMaxTranslation: Single; virtual; cdecl; abstract;
    procedure SetMaxRotation(v: Single); virtual; cdecl; abstract;
    function  GetMaxRotation: Single; virtual; cdecl; abstract;
  end;

  /// 里程计本体
  OcvOdometry = class
  public
    /// 仅深度：CV_16U 按毫米、CV_32F 按米；Rt 输出 4x4 CV_64F
    function  ComputeDepth(srcDepth, dstDepth, Rt: OcvMat): Integer; virtual; cdecl; abstract;
    /// 深度 + 彩色（RGB_DEPTH 模式）：4 张图都要给
    function  ComputeRGBD(srcDepth, srcRGB, dstDepth, dstRGB, Rt: OcvMat): Integer; virtual; cdecl; abstract;
    /// 把内部法向计算器取到 dst（dst 由调用方创建，内容会被覆盖）
    procedure GetNormalsComputer(dst: OcvRgbdNormals); virtual; cdecl; abstract;
  end;

  /// 体素融合参数袋
  OcvVolumeSettings = class
  public
    /// 积分阶段使用的深度图尺寸
    procedure SetIntegrateWidth(v: Integer); virtual; cdecl; abstract;
    function  GetIntegrateWidth: Integer; virtual; cdecl; abstract;
    procedure SetIntegrateHeight(v: Integer); virtual; cdecl; abstract;
    function  GetIntegrateHeight: Integer; virtual; cdecl; abstract;
    /// raycast 输出尺寸
    procedure SetRaycastWidth(v: Integer); virtual; cdecl; abstract;
    function  GetRaycastWidth: Integer; virtual; cdecl; abstract;
    procedure SetRaycastHeight(v: Integer); virtual; cdecl; abstract;
    function  GetRaycastHeight: Integer; virtual; cdecl; abstract;
    /// 深度缩放因子（毫米 -> 米一般取 1/1000）
    procedure SetDepthFactor(v: Single); virtual; cdecl; abstract;
    function  GetDepthFactor: Single; virtual; cdecl; abstract;
    procedure SetVoxelSize(v: Single); virtual; cdecl; abstract;
    function  GetVoxelSize: Single; virtual; cdecl; abstract;
    /// TSDF 截断距离，一般取 4 * voxelSize
    procedure SetTsdfTruncateDistance(v: Single); virtual; cdecl; abstract;
    function  GetTsdfTruncateDistance: Single; virtual; cdecl; abstract;
    procedure SetMaxDepth(v: Single); virtual; cdecl; abstract;
    function  GetMaxDepth: Single; virtual; cdecl; abstract;
    procedure SetMaxWeight(v: Integer); virtual; cdecl; abstract;
    function  GetMaxWeight: Integer; virtual; cdecl; abstract;
    procedure SetRaycastStepFactor(v: Single); virtual; cdecl; abstract;
    function  GetRaycastStepFactor: Single; virtual; cdecl; abstract;
    /// 体素分辨率：[256,256,256]；set 传 3x1 CV_32S，get 回来是 1x3 行向量
    procedure SetVolumeResolution(v: OcvMat); virtual; cdecl; abstract;
    procedure GetVolumeResolution(dst: OcvMat); virtual; cdecl; abstract;
    /// 体积位姿 4x4 CV_64F
    procedure SetVolumePose(v: OcvMat); virtual; cdecl; abstract;
    procedure GetVolumePose(dst: OcvMat); virtual; cdecl; abstract;
    /// 积分 / raycast 阶段的相机内参 3x3
    procedure SetCameraIntegrateIntrinsics(v: OcvMat); virtual; cdecl; abstract;
    procedure SetCameraRaycastIntrinsics(v: OcvMat); virtual; cdecl; abstract;
  end;

  /// TSDF 体积
  OcvVolume = class
  public
    /// depth 单通道；pose 为 4x4 相机位姿
    procedure IntegrateDepth(depth, pose: OcvMat); virtual; cdecl; abstract;
    procedure IntegrateDepthColor(depth, color, pose: OcvMat); virtual; cdecl; abstract;
    /// 用相机位姿把体积投影成点云（points/normals: RaycastHeight x RaycastWidth x 3 CV_32F）
    procedure Raycast(cameraPose, points, normals: OcvMat); virtual; cdecl; abstract;
    procedure RaycastColor(cameraPose, points, normals, colors: OcvMat); virtual; cdecl; abstract;
    /// 把体积里全部有效点/法向导出成 Nx3 列表
    procedure FetchPointsNormals(points, normals: OcvMat); virtual; cdecl; abstract;
    procedure FetchPointsNormalsColors(points, normals, colors: OcvMat); virtual; cdecl; abstract;
    procedure Reset; virtual; cdecl; abstract;
    function  GetVisibleBlocks: Integer; virtual; cdecl; abstract;
    function  GetTotalVolumeUnits: Double; virtual; cdecl; abstract;
  end;

/// rows/cols 必须与点图一致；depth 传 CV_32F(5) 或 CV_64F(6)；K 可为 nil
/// windowSize 只能是 1/3/5/7；diffThreshold 默认 50；method: 0=FALS 1=LINEMOD 2=SRI 3=CROSS_PRODUCT
function  CreateOcvRgbdNormals(rows, cols, depth: Integer; K: OcvMat; windowSize: Integer;
                              diffThreshold: Single; method: Integer): OcvRgbdNormals; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRgbdNormals';
procedure DestroyOcvRgbdNormals(p: OcvRgbdNormals); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvRgbdNormals';

function  CreateOcvOdometrySettings: OcvOdometrySettings; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOdometrySettings';
procedure DestroyOcvOdometrySettings(p: OcvOdometrySettings); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvOdometrySettings';

/// otype: 0=仅深度 1=仅彩色 2=深度+彩色；algtype: 0=COMMON 1=FAST
function  CreateOcvOdometry(otype: Integer; settings: OcvOdometrySettings; algtype: Integer): OcvOdometry; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvOdometry';
procedure DestroyOcvOdometry(p: OcvOdometry); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvOdometry';

/// volumeType: 0=TSDF 1=HashTSDF 2=ColorTSDF 3=ColorHashTSDF
function  CreateOcvVolumeSettings(volumeType: Integer): OcvVolumeSettings; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVolumeSettings';
procedure DestroyOcvVolumeSettings(p: OcvVolumeSettings); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvVolumeSettings';

function  CreateOcvVolume(settings: OcvVolumeSettings): OcvVolume; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVolume';
procedure DestroyOcvVolume(p: OcvVolume); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvVolume';


//==============================================================================
//  geometry 计算几何 / 3D 点云分割
//------------------------------------------------------------------------------
//  说明: OpenCV 5 把 calib3d 拆成 calib / geometry / stereo。2D 部分
//        (contourArea / minAreaRect / moments ...) 已在 imgproc 封装，
//        这里补新增的 3D 点云部分：
//          SACSegmentation —— RANSAC 拟合平面/球
//          RegionGrowing3D —— 按法向夹角做区域生长
//          采样与法向估计   —— voxelGrid / farthestPoint / random / normalEstimate
//  点云格式: Nx3 CV_32F（或 3xN）
//==============================================================================
type
  /// RANSAC 拟合平面 / 球
  OcvSacSegmentation = class
  public
    /// inputPts: Nx3 CV_32F；labels: Nx1 CV_32S；models: 每行一个模型系数(CV_64F)
    /// 返回最终得到的模型个数
    function  Segment(inputPts, labels, models: OcvMat): Integer; virtual; cdecl; abstract;
    /// 0=PLANE（系数 a,b,c,d） 1=SPHERE（系数 cx,cy,cz,r）
    procedure SetSacModelType(v: Integer); virtual; cdecl; abstract;
    function  GetSacModelType: Integer; virtual; cdecl; abstract;
    /// 目前只有 0=RANSAC
    procedure SetSacMethodType(v: Integer); virtual; cdecl; abstract;
    function  GetSacMethodType: Integer; virtual; cdecl; abstract;
    /// 内点判定阈值（点到模型的距离）
    procedure SetDistanceThreshold(v: Double); virtual; cdecl; abstract;
    function  GetDistanceThreshold: Double; virtual; cdecl; abstract;
    /// 只对球模型有效
    procedure SetRadiusLimits(rmin, rmax: Double); virtual; cdecl; abstract;
    procedure GetRadiusLimits(rmin, rmax: PDouble); virtual; cdecl; abstract;
    procedure SetMaxIterations(v: Integer); virtual; cdecl; abstract;
    function  GetMaxIterations: Integer; virtual; cdecl; abstract;
    procedure SetConfidence(v: Double); virtual; cdecl; abstract;
    function  GetConfidence: Double; virtual; cdecl; abstract;
    procedure SetNumberOfModelsExpected(v: Integer); virtual; cdecl; abstract;
    function  GetNumberOfModelsExpected: Integer; virtual; cdecl; abstract;
    procedure SetParallel(v: Integer); virtual; cdecl; abstract;
    function  GetParallel: Integer; virtual; cdecl; abstract;
    /// 随机数种子状态（用 Double 传，超过 2^53 会丢精度）
    procedure SetRandomGeneratorState(v: Double); virtual; cdecl; abstract;
    function  GetRandomGeneratorState: Double; virtual; cdecl; abstract;
  end;

  /// 按法向夹角做区域生长分割
  OcvRegionGrowing3D = class
  public
    /// regions 里每个元素是一个 Nx1 CV_32S 的点索引列表；labels 为 Nx1 CV_32S
    /// nnIdx: NxK CV_32S，每行是某点的近邻索引（负数截断该行）；传 nil 时内部用 kd-tree
    ///        现场算近邻（K = MaxNumberOfNeighbors，<=1 按 10）。返回区域个数
    function  Segment(regions: OcvMatVector; labels, inputPts, normals, nnIdx: OcvMat): Integer; virtual; cdecl; abstract;
    procedure SetMinSize(v: Integer); virtual; cdecl; abstract;
    function  GetMinSize: Integer; virtual; cdecl; abstract;
    procedure SetMaxSize(v: Integer); virtual; cdecl; abstract;
    function  GetMaxSize: Integer; virtual; cdecl; abstract;
    /// 1 = 平滑模式（比较当前点与邻居法向），0 = 比较种子点与当前点
    procedure SetSmoothModeFlag(v: Integer); virtual; cdecl; abstract;
    function  GetSmoothModeFlag: Integer; virtual; cdecl; abstract;
    /// 法向夹角阈值，弧度；默认 30 度
    procedure SetSmoothnessThreshold(v: Double); virtual; cdecl; abstract;
    function  GetSmoothnessThreshold: Double; virtual; cdecl; abstract;
    /// 曲率阈值，默认 0.05；未设置曲率时该项不生效
    procedure SetCurvatureThreshold(v: Double); virtual; cdecl; abstract;
    function  GetCurvatureThreshold: Double; virtual; cdecl; abstract;
    procedure SetMaxNumberOfNeighbors(v: Integer); virtual; cdecl; abstract;
    function  GetMaxNumberOfNeighbors: Integer; virtual; cdecl; abstract;
    procedure SetNumberOfRegions(v: Integer); virtual; cdecl; abstract;
    function  GetNumberOfRegions: Integer; virtual; cdecl; abstract;
    procedure SetNeedSort(v: Integer); virtual; cdecl; abstract;
    function  GetNeedSort: Integer; virtual; cdecl; abstract;
    /// 种子点索引 Nx1 CV_32S；传 nil 用默认策略
    procedure SetSeeds(v: OcvMat); virtual; cdecl; abstract;
    procedure GetSeeds(dst: OcvMat); virtual; cdecl; abstract;
    /// 每点曲率 Nx1 CV_32F；传 nil 表示不设置
    procedure SetCurvatures(v: OcvMat); virtual; cdecl; abstract;
    procedure GetCurvatures(dst: OcvMat); virtual; cdecl; abstract;
  end;

  /// 点云采样 / 法向估计（无状态纯函数集合）
  OcvGeometry = class
  public
    /// 体素栅格降采样；flags 输出 1xN CV_8S（1=该点被选为体素代表），返回选中点数(=体素数)
    function  VoxelGridSampling(flags, inputPts: OcvMat; length, width, height: Single): Integer; virtual; cdecl; abstract;
    /// 最远点采样；flags 输出 1xN CV_8S（1=选中），返回选中点数；sampleSize 必须 < 点数
    function  FarthestPointSampling(flags, inputPts: OcvMat; sampleSize: Integer; distLowerLimit: Single): Integer; virtual; cdecl; abstract;
    /// 按比例的 FPS，scale ∈ (0,1)
    function  FarthestPointSamplingScale(flags, inputPts: OcvMat; scale, distLowerLimit: Single): Integer; virtual; cdecl; abstract;
    /// 随机采样出固定点数，sampled 为 Kx3 CV_32F；sampleSize 必须 < 点数
    procedure RandomSampling(sampled, inputPts: OcvMat; sampleSize: Integer); virtual; cdecl; abstract;
    procedure RandomSamplingScale(sampled, inputPts: OcvMat; scale: Single); virtual; cdecl; abstract;
    /// PCA 法向估计；normals 为 Nx3 CV_32F，curvatures 为 Nx1 CV_32F；k >= 2
    procedure NormalEstimate(normals, curvatures, inputPts: OcvMat; k: Integer); virtual; cdecl; abstract;
  end;

/// modelType: 0=PLANE 1=SPHERE；method: 0=RANSAC；threshold 常用 0.5；maxIterations 常用 1000
function  CreateOcvSacSegmentation(modelType, method: Integer; threshold: Double; maxIterations: Integer): OcvSacSegmentation; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSacSegmentation';
procedure DestroyOcvSacSegmentation(p: OcvSacSegmentation); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvSacSegmentation';

function  CreateOcvRegionGrowing3D: OcvRegionGrowing3D; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRegionGrowing3D';
procedure DestroyOcvRegionGrowing3D(p: OcvRegionGrowing3D); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvRegionGrowing3D';

function  CreateOcvGeometry: OcvGeometry; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvGeometry';
procedure DestroyOcvGeometry(p: OcvGeometry); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvGeometry';

//==============================================================================
//  ccalib 全向相机（Mei 模型）标定
//------------------------------------------------------------------------------
//  说明: 适用于鱼眼 / 折反射全景相机。参数为 K=[fx s cx;0 fy cy;0 0 1]、
//        D=[k1 k2 p1 p2] 以及反射镜参数 xi。
//        ccalib 的 CustomPattern 依赖已被 OpenCV 5 移除的 FeatureDetector 基类，
//        没有可封装入口，因此本模块只提供 omnidir 部分。
//  rectification flags: 0=透视 1=柱面 2=经纬 3=球极
//==============================================================================
type
  OcvCcalib = class
  public
    /// 世界点 -> 像素；objectPoints: Nx1 CV_32FC3 或 Nx3 CV_32F；jacobian 可为 nil
    procedure ProjectPoints(objectPoints, imagePoints, rvec, tvec, K: OcvMat; xi: Double; D, jacobian: OcvMat); virtual; cdecl; abstract;
    /// 像素 -> 归一化坐标；R 可为 nil（单位阵）
    procedure UndistortPoints(distorted, undistorted, K, D: OcvMat; xi: Double; R: OcvMat); virtual; cdecl; abstract;
    /// 去畸变+校正映射；m1type 常用 CV_32FC1(5) 或 CV_16SC2(11)
    procedure InitUndistortRectifyMap(K, D: OcvMat; xi: Double; R, P: OcvMat; width, height, m1type: Integer; map1, map2: OcvMat; flags: Integer); virtual; cdecl; abstract;
    /// 全向图 -> 透视/柱面等；Knew 可为 nil，new 尺寸传 0 表示沿用输入尺寸，R 可为 nil
    procedure UndistortImage(distorted, undistorted, K, D: OcvMat; xi: Double; flags: Integer; Knew: OcvMat; newWidth, newHeight: Integer; R: OcvMat); virtual; cdecl; abstract;
    /// 标定：K/D 输出，xi 传 1x1 CV_64F（in/out）；返回重投影误差
    function  Calibrate(objectPoints, imagePoints: OcvMatVector; width, height: Integer; K, xi, D: OcvMat; rvecs, tvecs: OcvMatVector; flags: Integer; criteria: POcvTermCriteria): Double; virtual; cdecl; abstract;
    /// 双全向相机标定；rvec/tvec 是两相机之间的位姿
    function  StereoCalibrate(objectPoints, imagePoints1, imagePoints2: OcvMatVector; w1, h1, w2, h2: Integer; K1, xi1, D1, K2, xi2, D2, rvec, tvec: OcvMat; rvecsL, tvecsL: OcvMatVector; flags: Integer; criteria: POcvTermCriteria): Double; virtual; cdecl; abstract;
    procedure StereoRectify(R, T, R1, R2: OcvMat); virtual; cdecl; abstract;
    /// 双目全向三维重建；pointCloud 可为 nil；pointType: 0=XYZ 1=XYZRGB
    procedure StereoReconstruct(image1, image2, K1, D1: OcvMat; xi1: Double; K2, D2: OcvMat; xi2: Double; R, T: OcvMat; flag, numDisparities, sadWindowSize: Integer; disparity, image1Rec, image2Rec: OcvMat; newWidth, newHeight: Integer; Knew, pointCloud: OcvMat; pointType: Integer); virtual; cdecl; abstract;
  end;

function  CreateOcvCcalib: OcvCcalib; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCcalib';
procedure DestroyOcvCcalib(p: OcvCcalib); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCcalib';

//==============================================================================
//  bioinspired 生物启发视觉
//------------------------------------------------------------------------------
//  说明: Retina 是人眼视网膜模型，输出两路：
//          Parvo —— 细节/纹理（小细胞通路）
//          Magno —— 运动/瞬变（大细胞通路）
//        输入必须是创建时的尺寸：单色 CV_8UC1 或彩色 CV_8UC3。
//==============================================================================
type
  OcvRetina = class
  public
    function  GetInputWidth: Integer; virtual; cdecl; abstract;
    function  GetInputHeight: Integer; virtual; cdecl; abstract;
    function  GetOutputWidth: Integer; virtual; cdecl; abstract;
    function  GetOutputHeight: Integer; virtual; cdecl; abstract;
    procedure SetupDefault; virtual; cdecl; abstract;
    /// update 参数文件；失败时可选择是否回落默认参数
    procedure Setup(paramFile: PAnsiChar; applyDefaultOnFailure: Integer); virtual; cdecl; abstract;
    /// 把当前参数存成 xml
    procedure Write(fileName: PAnsiChar); virtual; cdecl; abstract;
    /// 返回参数文本（指针在下次调用前有效）
    function  PrintSetup: PAnsiChar; virtual; cdecl; abstract;
    /// 处理一帧
    procedure Run(input: OcvMat); virtual; cdecl; abstract;
    procedure GetParvo(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetParvoRaw(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetMagno(dst: OcvMat); virtual; cdecl; abstract;
    procedure GetMagnoRaw(dst: OcvMat); virtual; cdecl; abstract;
    procedure ApplyFastToneMapping(input, dst: OcvMat); virtual; cdecl; abstract;
    /// 输入级参数：彩色模式、归一化、光电感受器灵敏度/时间/空间常数、
    /// 水平细胞增益与时空常数、神经节细胞灵敏度
    procedure SetupOPLandIPLParvo(colorMode, normaliseOutput: Integer; photoLocalAdaptSensitivity, photoTemporalConstant, photoSpatialConstant, horizontalCellsGain, hcellsTemporalConstant, hcellsSpatialConstant, ganglionCellsSensitivity: Single); virtual; cdecl; abstract;
    /// magno 通道参数：归一化、parasol beta/tau/k、amacrin 截止频率、V0 压缩、局部适应 tau/k
    procedure SetupIPLMagno(normaliseOutput: Integer; parasolCellsBeta, parasolCellsTau, parasolCellsK, amacrinCellsTemporalCutFrequency, v0CompressionParameter, localAdaptintegrationTau, localAdaptintegrationK: Single); virtual; cdecl; abstract;
    procedure SetColorSaturation(saturateColors: Integer; saturationValue: Single); virtual; cdecl; abstract;
    procedure ClearBuffers; virtual; cdecl; abstract;
    procedure ActivateMovingContoursProcessing(v: Integer); virtual; cdecl; abstract;
    procedure ActivateContoursProcessing(v: Integer); virtual; cdecl; abstract;
  end;

//  !! RetinaFastToneMapping（独立类）在本 OpenCV 5.1-dev 构建下会随机崩进程
//     （实测 create 后只要 setup 或 applyFastToneMapping 就 10%~30% 概率触发
//       0xC0000374 堆损坏 / 0xC0000409），因此**不导出**。
//     需要色调映射请用 OcvRetina.ApplyFastToneMapping（实测稳定）。

  /// 瞬态区域（运动目标）分割
  OcvTransientAreasSegmentation = class
  public
    function  GetWidth: Integer; virtual; cdecl; abstract;
    function  GetHeight: Integer; virtual; cdecl; abstract;
    procedure SetupDefault; virtual; cdecl; abstract;
    procedure Setup(paramFile: PAnsiChar; applyDefaultOnFailure: Integer); virtual; cdecl; abstract;
    procedure Write(fileName: PAnsiChar); virtual; cdecl; abstract;
    function  PrintSetup: PAnsiChar; virtual; cdecl; abstract;
    /// 输入一帧（通常是 Retina 的 Magno 输出）
    procedure Run(input: OcvMat; channelIndex: Integer); virtual; cdecl; abstract;
    procedure GetSegmentationPicture(dst: OcvMat); virtual; cdecl; abstract;
    procedure ClearAllBuffers; virtual; cdecl; abstract;
  end;

/// colorMode: 0=灰度 1=彩色；colorSampling: 0=RANDOM 1=DIAGONAL 2=BAYER
function  CreateOcvRetina(width, height, colorMode, colorSampling, useLogSampling: Integer; reductionFactor, samplingStrength: Single): OcvRetina; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRetina';
/// 简版：灰度、无 log 采样
function  CreateOcvRetinaSimple(width, height: Integer): OcvRetina; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvRetinaSimple';
procedure DestroyOcvRetina(p: OcvRetina); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvRetina';

function  CreateOcvTransientAreasSegmentation(width, height: Integer): OcvTransientAreasSegmentation; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvTransientAreasSegmentation';
procedure DestroyOcvTransientAreasSegmentation(p: OcvTransientAreasSegmentation); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvTransientAreasSegmentation';

//==============================================================================
//  hdf HDF5 文件读写
//------------------------------------------------------------------------------
//  说明: 把 Mat / 标量 / 字符串 存进 .h5，或读回来。
//        文件结构：分组(group) -> 数据集(dataset) / 属性(attribute)。
//  用法:
//    h := CreateOcvHdf5('data.h5', 0);
//    h.DsCreate(100, 3, CV_32FC1, 'pts', 0);
//    h.DsWrite(pts, 'pts');
//    h.Close;
//  注意: 写数据集前必须先 DsCreate；读之前数据集必须已存在。
//==============================================================================
type
  OcvHdf5 = class
  public
    /// 关闭文件，之后对象不可再用
    procedure Close; virtual; cdecl; abstract;
    /// 建分组，例如 'calib/cam0'
    procedure GrCreate(aLabel: PAnsiChar); virtual; cdecl; abstract;
    /// 标签是否存在（分组/数据集都算）
    function  HlExists(aLabel: PAnsiChar): Integer; virtual; cdecl; abstract;
    function  AtExists(atLabel: PAnsiChar): Integer; virtual; cdecl; abstract;
    procedure AtDelete(atLabel: PAnsiChar); virtual; cdecl; abstract;
    procedure AtWriteInt(value: Integer; atLabel: PAnsiChar); virtual; cdecl; abstract;
    function  AtReadInt(atLabel: PAnsiChar): Integer; virtual; cdecl; abstract;
    procedure AtWriteDouble(value: Double; atLabel: PAnsiChar); virtual; cdecl; abstract;
    function  AtReadDouble(atLabel: PAnsiChar): Double; virtual; cdecl; abstract;
    procedure AtWriteString(value, atLabel: PAnsiChar); virtual; cdecl; abstract;
    function  AtReadString(atLabel: PAnsiChar): PAnsiChar; virtual; cdecl; abstract;
    procedure AtWriteMat(value: OcvMat; atLabel: PAnsiChar); virtual; cdecl; abstract;
    procedure AtReadMat(dst: OcvMat; atLabel: PAnsiChar); virtual; cdecl; abstract;
    /// 建二维数据集；compressLevel 0 = 不压缩，1..9 越大越慢越小
    procedure DsCreate(rows, cols, aType: Integer; aLabel: PAnsiChar; compressLevel: Integer); virtual; cdecl; abstract;
    /// 建 N 维数据集；sizes 传 1xN CV_32S
    procedure DsCreateND(sizes: OcvMat; aType: Integer; aLabel: PAnsiChar); virtual; cdecl; abstract;
    procedure DsWrite(value: OcvMat; aLabel: PAnsiChar); virtual; cdecl; abstract;
    procedure DsRead(dst: OcvMat; aLabel: PAnsiChar); virtual; cdecl; abstract;
    /// 维度放进 1xN CV_32S
    procedure DsGetSize(dst: OcvMat; aLabel: PAnsiChar); virtual; cdecl; abstract;
    /// 返回 CV_8UC1 / CV_32FC1 之类的类型编号
    function  DsGetType(aLabel: PAnsiChar): Integer; virtual; cdecl; abstract;
    function  KpGetSize(aLabel: PAnsiChar): Integer; virtual; cdecl; abstract;
  end;

/// 文件不存在时新建，存在则读写打开（mode 目前未使用，传 0 即可）
function  CreateOcvHdf5(filename: PAnsiChar; mode: Integer): OcvHdf5; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvHdf5';
procedure DestroyOcvHdf5(p: OcvHdf5); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvHdf5';

//==============================================================================
//  sfm 运动恢复结构（Structure from Motion）
//------------------------------------------------------------------------------
//  说明: 基础构件 + 一条端到端流水线（libmv/Ceres）。
//  数据约定（全模块统一，很容易踩坑）:
//    2D 点：每帧一个 Mat，尺寸 2xN，类型 CV_64F（不是 Nx2！）
//    3D 点：3xN CV_64F
//    K 为 3x3 CV_64F，R 为 3x3，t 为 3x1
//  Reconstruct 对离群点非常敏感，先用 RANSAC 清理轨迹再喂进去。
//  !! 传进来的矩阵必须填满 !!
//     CreateOcvMat 不清零（和 cv::Mat 一样），K 少填一个元素、
//     t 只写 (0,0) 留两个元素没写，都会让 KRtFromProjection 返回
//     tz=1e248 这种天文数字、三角化误差变成 INF。
//     习惯做法：CreateOcvMat 之后先 SetTo(0,0,0,0,nil)，
//     或者直接用 m.CreateZeros / m.CreateEye。
//     实测补齐初始化后 sfm 这一组函数 100% 稳定（probes/probe_sfm4.cpp）。
//==============================================================================
type
  OcvSfm = class
  public
    // ---- 投影矩阵 <-> K,R,t ----
    procedure ProjectionFromKRt(K, R, t, P: OcvMat); virtual; cdecl; abstract;
    procedure KRtFromProjection(P, K, R, t: OcvMat); virtual; cdecl; abstract;
    // ---- 本质矩阵 / 基础矩阵 ----
    procedure EssentialFromFundamental(F, K1, K2, E: OcvMat); virtual; cdecl; abstract;
    procedure FundamentalFromEssential(E, K1, K2, F: OcvMat); virtual; cdecl; abstract;
    procedure EssentialFromRt(R1, t1, R2, t2, E: OcvMat); virtual; cdecl; abstract;
    procedure FundamentalFromProjections(P1, P2, F: OcvMat); virtual; cdecl; abstract;
    procedure ProjectionsFromFundamental(F, P1, P2: OcvMat); virtual; cdecl; abstract;
    procedure NormalizeFundamental(F, Fn: OcvMat); virtual; cdecl; abstract;
    procedure NormalizedEightPointSolver(x1, x2, F: OcvMat); virtual; cdecl; abstract;
    /// RANSAC 七点法；返回最优误差，inliers 输出 1xN CV_32S
    function  FundamentalFromCorrespondences7PointRobust(x1, x2: OcvMat; maxError: Double; F, inliers: OcvMat; outliersProbability: Double): Double; virtual; cdecl; abstract;
    /// RANSAC 八点法
    function  FundamentalFromCorrespondences8PointRobust(x1, x2: OcvMat; maxError: Double; F, inliers: OcvMat; outliersProbability: Double): Double; virtual; cdecl; abstract;
    // ---- 运动恢复 ----
    /// 由本质矩阵分解出 4 组 (R,t) 候选
    procedure MotionFromEssential(E: OcvMat; Rs, ts: OcvMatVector); virtual; cdecl; abstract;
    /// 用一对点从 4 组候选里挑唯一解，返回候选下标
    function  MotionFromEssentialChooseSolution(Rs, ts: OcvMatVector; K1, x1, K2, x2: OcvMat): Integer; virtual; cdecl; abstract;
    procedure RelativeCameraMotion(R1, t1, R2, t2, R, t: OcvMat); virtual; cdecl; abstract;
    // ---- 三角化 ----
    /// points2d: 每帧 2xN；projections: 每帧 3x4；points3d 输出 3xN
    procedure TriangulatePoints(points2d, projections: OcvMatVector; points3d: OcvMat); virtual; cdecl; abstract;
    /// 单个点在相机 (R,t) 下的深度 = (R*X)(2) + t(2)
    ///   R 必须 3x3、t 必须 3x1；X 为 3x1（欧氏）或 4x1（齐次）
    function  Depth(R, t, X: OcvMat): Double; virtual; cdecl; abstract;
    // ---- 坐标变换 ----
    procedure EuclideanToHomogeneous(srcEuc, dstHom: OcvMat); virtual; cdecl; abstract;
    procedure HomogeneousToEuclidean(srcHom, dstEuc: OcvMat); virtual; cdecl; abstract;
    procedure ApplyTransformationToPoints(points, T, transformed: OcvMat); virtual; cdecl; abstract;
    /// 正交相机下由两组 2D 点估朝向：x2 = projection * (s*R*x1 + t)
    procedure ComputeOrientation(x1, x2: OcvMatVector; R, t: OcvMat; s: Double); virtual; cdecl; abstract;
    // ---- 归一化 / 预处理 ----
    procedure NormalizePoints(x, xNorm, T: OcvMat); virtual; cdecl; abstract;
    procedure NormalizeIsotropicPoints(x, xNorm, T: OcvMat); virtual; cdecl; abstract;
    procedure PreconditionerFromPoints(points, T: OcvMat); virtual; cdecl; abstract;
    procedure IsotropicPreconditionerFromPoints(points, T: OcvMat); virtual; cdecl; abstract;
    procedure MeanAndVarianceAlongRows(A, mean, variance: OcvMat); virtual; cdecl; abstract;
    /// 端到端重建；K 会原地细化，Rs/Ts 输出每帧位姿，points3d 输出 3xN；返回帧数
    function  Reconstruct(points2d, Rs, Ts: OcvMatVector; K, points3d: OcvMat; isProjective: Integer): Integer; virtual; cdecl; abstract;
  end;

function  CreateOcvSfm: OcvSfm; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvSfm';
procedure DestroyOcvSfm(p: OcvSfm); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvSfm';

//==============================================================================
//  videostab 视频稳像
//------------------------------------------------------------------------------
//  说明: 把抖动视频的每帧拉回平滑轨迹。管线：
//          GFTT 角点 -> 光流跟踪 -> RANSAC 估全局运动 -> 运动滤波 -> 补边
//        OnePass 只看前后 radius 帧，快；TwoPass 先跑一遍全局轨迹，稳。
//  用法（TwoPass）:
//    s := CreateOcvVideoStabilizer(1, 4, 15);   // 两遍 / MM_AFFINE / radius=15
//    for i := 0 to N-1 do s.AddFrame(frames[i]);
//    s.Reset;                                   // 触发第一遍
//    while s.NextFrame(dst) = 1 do ...          // 逐帧取稳像结果
//  注意: 帧必须同尺寸 CV_8UC1；TwoPass 必须先把帧加完再 Reset。
//==============================================================================
type
  OcvVideoStabilizer = class
  public
    procedure AddFrame(frame: OcvMat); virtual; cdecl; abstract;
    procedure ClearFrames; virtual; cdecl; abstract;
    function  GetFrameCount: Integer; virtual; cdecl; abstract;
    /// 平滑窗口半径，常用 15
    procedure SetRadius(v: Integer); virtual; cdecl; abstract;
    function  GetRadius: Integer; virtual; cdecl; abstract;
    /// 边框裁切比例 0..1
    procedure SetTrimRatio(v: Single); virtual; cdecl; abstract;
    function  GetTrimRatio: Single; virtual; cdecl; abstract;
    /// 补边方式，默认 BORDER_REPLICATE(1)
    procedure SetBorderMode(v: Integer); virtual; cdecl; abstract;
    function  GetBorderMode: Integer; virtual; cdecl; abstract;
    /// 0=平移 1=平移+缩放 2=旋转 3=相似 4=仿射 5=单应
    procedure SetMotionModel(v: Integer); virtual; cdecl; abstract;
    function  GetMotionModel: Integer; virtual; cdecl; abstract;
    /// OnePass 的高斯滤波参数（stdev < 0 表示按半径自动取）
    procedure SetFilterParams(r: Integer; stdev: Single); virtual; cdecl; abstract;
    procedure SetLogToStdout(v: Integer); virtual; cdecl; abstract;
    /// 重建管线；参数改动后必须调用（TwoPass 会在这里跑第一遍）
    procedure Reset; virtual; cdecl; abstract;
    /// 取下一帧稳像结果；1 = 成功，0 = 已结束
    function  NextFrame(dst: OcvMat): Integer; virtual; cdecl; abstract;
  end;

/// isTwoPass: 1=两遍（效果优先） 0=单遍（速度优先）
function  CreateOcvVideoStabilizer(isTwoPass, motionModel, radius: Integer): OcvVideoStabilizer; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvVideoStabilizer';
procedure DestroyOcvVideoStabilizer(p: OcvVideoStabilizer); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvVideoStabilizer';


//==============================================================================
//  CUDA 系列（11 个模块，动态加载）
//------------------------------------------------------------------------------
//  说明: OpenCV CUDA 模块的包装。cv4d.dll 对 11 个 opencv_cuda*_5.dll 采用
//        延迟加载 —— 程序启动时不拉起它们；第一次调用任何 CUDA 工厂时才探测
//        CUDA 设备并预加载模块 DLL。环境不可用时所有 CreateXxx 返回 nil，
//        无 GPU / 无驱动机器上 cv4d.dll 本身照常加载。
//
//  GpuMat 用法: CreateOcvGpuMat 建对象 -> Upload(把 CPU OcvMat 传上 GPU) ->
//        调各模块方法 -> Download(结果传回) -> DestroyOcvGpuMat。
//        所有方法内部均为阻塞语义（等价 CUDA Null Stream）。
//
//  注意: CUDA 工厂失败的可能原因 —— 无 NVIDIA 显卡 / 驱动太旧 / 显卡算力
//        不被 SDK 支持 / 缺 opencv_cuda*_5.dll 及其连带 NPP/cuBLAS/cuFFT。
//==============================================================================
type
  POcvGpuMat = ^OcvGpuMat;

  /// GPU 内存块（对应 cv::cuda::GpuMat）
  OcvGpuMat = class
  public
    // ---- 基本信息 ----
    function  GetRows: Integer; virtual; cdecl; abstract;
    function  GetCols: Integer; virtual; cdecl; abstract;
    function  GetType: Integer; virtual; cdecl; abstract;
    function  GetDepth: Integer; virtual; cdecl; abstract;
    function  GetChannels: Integer; virtual; cdecl; abstract;
    function  GetElemSize1: Integer; virtual; cdecl; abstract;
    function  IsEmpty: Integer; virtual; cdecl; abstract;      // 1=空
    function  GetTotal: NativeUInt; virtual; cdecl; abstract;
    // ---- 生命周期 / 上传下载 ----
    procedure Create(rows, cols, matType: Integer); virtual; cdecl; abstract;
    procedure Release; virtual; cdecl; abstract;
    procedure Upload(host: OcvMat); virtual; cdecl; abstract;          // CPU -> GPU
    procedure Download(dst: OcvMat); virtual; cdecl; abstract;         // GPU -> CPU
    procedure CopyTo(dst: OcvGpuMat); virtual; cdecl; abstract;        // GPU -> GPU
    procedure SetTo(v0, v1, v2, v3: Double); virtual; cdecl; abstract; // 整块填充
  end;

  /// GpuMat 数组容器。AddGpu 复制一份进来，容器销毁时连带释放元素。
  OcvGpuMatVector = class
  public
    function  GetCount: Integer; virtual; cdecl; abstract;
    function  GetData: POcvGpuMat; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    procedure Reserve(n: Integer); virtual; cdecl; abstract;
    procedure Resize(n: Integer); virtual; cdecl; abstract;
    procedure AddPtr(src: POcvGpuMat; count: Integer); virtual; cdecl; abstract;
    procedure AddGpu(g: OcvGpuMat); virtual; cdecl; abstract;
    procedure GetAt(index: Integer; dst: OcvGpuMat); virtual; cdecl; abstract;
  end;

/// 建一个 GpuMat（等价 new cv::cuda::GpuMat(rows, cols, type)）
function  CreateOcvGpuMat(rows, cols, matType: Integer): OcvGpuMat; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvGpuMat';

/// GpuMat 数组容器 (AddGpu 复制进来, 容器销毁连带释放元素)
function  CreateOcvGpuMatVector: OcvGpuMatVector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvGpuMatVector';
procedure DestroyOcvGpuMatVector(p: OcvGpuMatVector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvGpuMatVector';
procedure DestroyOcvGpuMat(p: OcvGpuMat); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvGpuMat';

/// 返回可用 CUDA 设备数（0 = 无 CUDA 环境；-1 = OpenCV 未编译 CUDA 部分）
function  cv4d_CudaDeviceCount: Integer; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_CudaDeviceCount';
/// 当前设备名（TmpStr，需立即复制）；无 CUDA 时返回空串
function  cv4d_CudaDeviceName: PAnsiChar; cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_CudaDeviceName';

//==============================================================================
//  cudawarping —— 几何变换（无状态集合类）
//==============================================================================
type
  OcvCudaWarping = class
  public
    /// xmap/ymap 均为 CV_32FC1 GpuMat（可用 BuildWarpAffineMaps 生成）
    procedure Remap(src, xmap, ymap, dst: OcvGpuMat; flags, borderMode: Integer;
                    v0, v1, v2, v3: Double); virtual; cdecl; abstract;
    /// w/h 可为 0，此时按 fx/fy 缩放
    procedure Resize(src, dst: OcvGpuMat; w, h: Integer; fx, fy: Double;
                     interpolation: Integer); virtual; cdecl; abstract;
    /// M 为 CPU 侧 2x3 CV_32F/64F 矩阵；dst 尺寸 (w,h)
    procedure WarpAffine(src: OcvGpuMat; M: OcvMat; dst: OcvGpuMat; w, h, flags,
                         borderMode: Integer; v0, v1, v2, v3: Double); virtual; cdecl; abstract;
    /// 输出 xmap/ymap 为 CV_32FC1
    procedure BuildWarpAffineMaps(M: OcvMat; inverse, w, h: Integer;
                                  xmap, ymap: OcvGpuMat); virtual; cdecl; abstract;
    /// M 为 CPU 侧 3x3 CV_64F 矩阵
    procedure WarpPerspective(src: OcvGpuMat; M: OcvMat; dst: OcvGpuMat; w, h, flags,
                              borderMode: Integer; v0, v1, v2, v3: Double); virtual; cdecl; abstract;
    procedure BuildWarpPerspectiveMaps(M: OcvMat; inverse, w, h: Integer;
                                       xmap, ymap: OcvGpuMat); virtual; cdecl; abstract;
    procedure Rotate(src, dst: OcvGpuMat; w, h: Integer; angle, xShift, yShift: Double;
                     interpolation: Integer); virtual; cdecl; abstract;
    procedure PyrDown(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure PyrUp(src, dst: OcvGpuMat); virtual; cdecl; abstract;
  end;

function  CreateOcvCudaWarping: OcvCudaWarping; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaWarping';
procedure DestroyOcvCudaWarping(p: OcvCudaWarping); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaWarping';

//==============================================================================
//  cudaarithm —— GPU 算术 / 位运算 / 统计 / 矩阵运算
//==============================================================================
type
  OcvCudaArithm = class
  public
    procedure Add(a, b, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure AddScalar(a: OcvGpuMat; v0, v1, v2, v3: Double; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Subtract(a, b, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure SubtractScalar(a: OcvGpuMat; v0, v1, v2, v3: Double; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Multiply(a, b: OcvGpuMat; scale: Double; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure MultiplyScalar(a: OcvGpuMat; v0, v1, v2, v3: Double; scale: Double;
                             dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Divide(a, b: OcvGpuMat; scale: Double; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure DivideScalar(a: OcvGpuMat; v0, v1, v2, v3: Double; scale: Double;
                           dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Absdiff(a, b, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure AbsdiffScalar(a: OcvGpuMat; v0, v1, v2, v3: Double; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure AddWeighted(a: OcvGpuMat; alpha: Double; b: OcvGpuMat; beta: Double;
                          gamma: Double; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Abs(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Sqr(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Sqrt(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Exp(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Log(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Pow(src: OcvGpuMat; power: Double; dst: OcvGpuMat); virtual; cdecl; abstract;
    /// cmpop: CMP_EQ=0 CMP_GT=1 CMP_GE=2 CMP_LT=3 CMP_LE=4 CMP_NE=5
    procedure Compare(a, b: OcvGpuMat; cmpop: Integer; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure CompareScalar(a: OcvGpuMat; v0, v1, v2, v3: Double; cmpop: Integer;
                            dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Min(a, b, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Max(a, b, dst: OcvGpuMat); virtual; cdecl; abstract;
    /// 输出 CV_8U；下界/上界各 4 分量
    procedure InRange(src: OcvGpuMat; l0, l1, l2, l3, u0, u1, u2, u3: Double;
                      dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure BitwiseNot(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure BitwiseOr(a, b, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure BitwiseAnd(a, b, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure BitwiseXor(a, b, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Rshift(src: OcvGpuMat; v0, v1, v2, v3: Integer; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Lshift(src: OcvGpuMat; v0, v1, v2, v3: Integer; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Magnitude(x, y, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure MagnitudeSqr(x, y, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Phase(x, y, angle: OcvGpuMat; angleInDegrees: Integer); virtual; cdecl; abstract;
    procedure CartToPolar(x, y, mag, angle: OcvGpuMat; angleInDegrees: Integer); virtual; cdecl; abstract;
    procedure PolarToCart(mag, angle, x, y: OcvGpuMat; angleInDegrees: Integer); virtual; cdecl; abstract;
    procedure Transpose(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    /// flipCode: 0=上下 1=左右 -1=双向
    procedure Flip(src, dst: OcvGpuMat; flipCode: Integer); virtual; cdecl; abstract;
    procedure CopyMakeBorder(src, dst: OcvGpuMat; top, bottom, left, right,
                             borderType: Integer; v0, v1, v2, v3: Double); virtual; cdecl; abstract;
    /// src 为若干同尺寸单通道 GpuMat，按顺序合成多通道 dst
    procedure Merge(src: OcvGpuMatVector; dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Split(src: OcvGpuMat; dst: OcvGpuMatVector); virtual; cdecl; abstract;
    /// normType: NORM_INF=0 NORM_L1=1 NORM_L2=2（整图模板后，CUDA 只支持这三个）
    function  Norm(src: OcvGpuMat; normType: Integer): Double; virtual; cdecl; abstract;
    function  NormDiff(a, b: OcvGpuMat; normType: Integer): Double; virtual; cdecl; abstract;
    /// out4 指向 4 个 Double，按通道写入
    procedure Sum(src: OcvGpuMat; out4: PDouble); virtual; cdecl; abstract;
    procedure AbsSum(src: OcvGpuMat; out4: PDouble); virtual; cdecl; abstract;
    procedure SqrSum(src: OcvGpuMat; out4: PDouble); virtual; cdecl; abstract;
    function  CountNonZero(src: OcvGpuMat): Integer; virtual; cdecl; abstract;
    procedure MinMax(src: OcvGpuMat; minVal, maxVal: PDouble); virtual; cdecl; abstract;
    procedure MinMaxLoc(src: OcvGpuMat; minVal, maxVal: PDouble;
                        minLoc, maxLoc: PInteger); virtual; cdecl; abstract;
    procedure MeanStdDev(src: OcvGpuMat; mean4, stddev4: PDouble); virtual; cdecl; abstract;
    /// dim: 0=按行 1=按列；reduceOp: REDUCE_SUM=0 REDUCE_AVG=1 REDUCE_MAX=2 REDUCE_MIN=3
    procedure Reduce(src, dst: OcvGpuMat; dim, reduceOp, dtype: Integer); virtual; cdecl; abstract;
    procedure Normalize(src: OcvGpuMat; alpha, beta: Double; normType: Integer;
                        dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure Integral(src, sum: OcvGpuMat); virtual; cdecl; abstract;
    procedure SqrIntegral(src, sqsum: OcvGpuMat); virtual; cdecl; abstract;
    /// c 可为 nil；flags: GEMM_1_T=1 GEMM_2_T=2
    procedure Gemm(a, b: OcvGpuMat; alpha: Double; c: OcvGpuMat; beta: Double;
                   dst: OcvGpuMat; flags: Integer); virtual; cdecl; abstract;
    procedure Threshold(src, dst: OcvGpuMat; thresh, maxval: Double;
                        ttype: Integer); virtual; cdecl; abstract;
  end;

function  CreateOcvCudaArithm: OcvCudaArithm; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaArithm';
procedure DestroyOcvCudaArithm(p: OcvCudaArithm); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaArithm';

/// 查找表变换（lut 为 CPU 侧 OcvMat）
type
  OcvCudaLookUpTable = class
public
  procedure Transform(src, dst: OcvGpuMat); virtual; cdecl; abstract;
end;

function  CreateOcvCudaLookUpTable(lut: OcvMat): OcvCudaLookUpTable; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaLookUpTable';
procedure DestroyOcvCudaLookUpTable(p: OcvCudaLookUpTable); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaLookUpTable';

/// GPU DFT（建类时定尺寸与 flags）
type
  OcvCudaDft = class
  public
    procedure Compute(src, dst: OcvGpuMat); virtual; cdecl; abstract;
  end;

function  CreateOcvCudaDft(w, h, flags: Integer): OcvCudaDft; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaDft';
procedure DestroyOcvCudaDft(p: OcvCudaDft); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaDft';

/// GPU 卷积
type
  OcvCudaConvolution = class
  public
    /// ccorr: 1=相关 0=卷积
    procedure Convolve(image, templ, result: OcvGpuMat; ccorr: Integer); virtual; cdecl; abstract;
  end;

function  CreateOcvCudaConvolution(blockSize: Integer): OcvCudaConvolution; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaConvolution';
procedure DestroyOcvCudaConvolution(p: OcvCudaConvolution); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaConvolution';

//==============================================================================
//  cudafilters —— 13 种滤波统一走 OcvCudaFilter（Apply）
//==============================================================================
type
  OcvCudaFilter = class
  public
    procedure Apply(src, dst: OcvGpuMat); virtual; cdecl; abstract;
  end;

function  CreateOcvCudaBoxFilter(srcType, dstType, kw, kh, borderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaBoxFilter';
function  CreateOcvCudaLinearFilter(srcType, dstType: Integer; kernel: OcvMat; borderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaLinearFilter';
function  CreateOcvCudaLaplacianFilter(srcType, dstType, ksize: Integer; scale: Double): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaLaplacianFilter';
function  CreateOcvCudaSeparableLinearFilter(srcType, dstType: Integer; rowKernel, colKernel: OcvMat; rowBorderMode, colBorderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaSeparableLinearFilter';
function  CreateOcvCudaSobelFilter(srcType, dstType, dx, dy, ksize: Integer; scale: Double; rowBorderMode, colBorderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaSobelFilter';
function  CreateOcvCudaScharrFilter(srcType, dstType, dx, dy: Integer; scale: Double; rowBorderMode, colBorderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaScharrFilter';
function  CreateOcvCudaGaussianFilter(srcType, dstType, kw, kh: Integer; sigma1, sigma2: Double; rowBorderMode, colBorderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaGaussianFilter';
function  CreateOcvCudaMorphologyFilter(op, srcType: Integer; kernel: OcvMat; iterations: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaMorphologyFilter';
function  CreateOcvCudaBoxMaxFilter(srcType, kw, kh, borderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaBoxMaxFilter';
function  CreateOcvCudaBoxMinFilter(srcType, kw, kh, borderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaBoxMinFilter';
function  CreateOcvCudaRowSumFilter(srcType, dstType, ksize, anchor, borderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaRowSumFilter';
function  CreateOcvCudaColumnSumFilter(srcType, dstType, ksize, anchor, borderMode: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaColumnSumFilter';
function  CreateOcvCudaMedianFilter(srcType, windowSize, partition: Integer): OcvCudaFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaMedianFilter';
procedure DestroyOcvCudaFilter(p: OcvCudaFilter); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaFilter';

//==============================================================================
//  cudaimgproc —— GPU 图像处理
//==============================================================================
type
  /// 无状态函数集合
  OcvCudaImgproc = class
  public
    procedure CvtColor(src, dst: OcvGpuMat; code, dcn: Integer); virtual; cdecl; abstract;
    procedure Demosaicing(src, dst: OcvGpuMat; code, dcn: Integer); virtual; cdecl; abstract;
    /// dstOrder: 新通道 i = 旧通道 dstOrder[i]
    procedure SwapChannels(image: OcvGpuMat; o0, o1, o2, o3: Integer); virtual; cdecl; abstract;
    /// forward: 1=加 Gamma 0=去 Gamma
    procedure GammaCorrection(src, dst: OcvGpuMat; forward: Integer); virtual; cdecl; abstract;
    /// alphaOp: ALPHA_OVER=0 ALPHA_IN=1 ALPHA_OUT=2 ALPHA_ATOP=3 ALPHA_XOR=4 ALPHA_PREMUL=5
    procedure AlphaComp(img1, img2, dst: OcvGpuMat; alphaOp: Integer); virtual; cdecl; abstract;
    /// 单通道 256-bin 直方图，输出 CV_32S 1x256
    procedure CalcHist(src, hist: OcvGpuMat); virtual; cdecl; abstract;
    procedure EqualizeHist(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure EvenLevels(levels: OcvGpuMat; nLevels, lowerLevel, upperLevel: Integer); virtual; cdecl; abstract;
    procedure HistEven(src, hist: OcvGpuMat; histSize, lowerLevel, upperLevel: Integer); virtual; cdecl; abstract;
    /// levels 为每 bin 边界（CV_32S 1x(n+1)）
    procedure HistRange(src, hist, levels: OcvGpuMat); virtual; cdecl; abstract;
    procedure MeanShiftFiltering(src, dst: OcvGpuMat; sp, sr: Integer; crit: POcvTermCriteria); virtual; cdecl; abstract;
    procedure MeanShiftProc(src, dstR, dstSP: OcvGpuMat; sp, sr: Integer; crit: POcvTermCriteria); virtual; cdecl; abstract;
    /// dst 为 CPU 侧 OcvMat（分割后彩色标签图）
    procedure MeanShiftSegmentation(src: OcvGpuMat; dst: OcvMat; sp, sr, minsize: Integer; crit: POcvTermCriteria); virtual; cdecl; abstract;
    procedure BilateralFilter(src, dst: OcvGpuMat; kernelSize: Integer; sigmaColor, sigmaSpatial: Single; borderMode: Integer); virtual; cdecl; abstract;
    procedure BlendLinear(img1, img2, w1, w2, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure ConnectedComponents(image, labels: OcvGpuMat; connectivity, ltype: Integer); virtual; cdecl; abstract;
  end;

  OcvCudaClahe = class
  public
    procedure Apply(src, dst: OcvGpuMat); virtual; cdecl; abstract;
    procedure SetClipLimit(clipLimit: Double); virtual; cdecl; abstract;
    procedure SetTilesGridSize(tilesX, tilesY: Integer); virtual; cdecl; abstract;
    procedure CollectGarbage; virtual; cdecl; abstract;
  end;

  OcvCudaCanny = class
  public
    procedure Detect(image, edges: OcvGpuMat); virtual; cdecl; abstract;
    procedure DetectDxDy(dx, dy, edges: OcvGpuMat); virtual; cdecl; abstract;
    procedure SetLowThreshold(v: Double); virtual; cdecl; abstract;
    procedure SetHighThreshold(v: Double); virtual; cdecl; abstract;
    procedure SetAppertureSize(v: Integer); virtual; cdecl; abstract;
    procedure SetL2Gradient(v: Integer); virtual; cdecl; abstract;  // 1/0
  end;

  OcvCudaHoughLines = class
  public
    /// lines 输出 GpuMat 内部表示，用 DownloadResults 取回
    procedure Detect(src, lines: OcvGpuMat); virtual; cdecl; abstract;
    /// dLines -> hLines(Nx4 CV_32F rho/theta/x1/y1) + hVotes(Nx1 CV_32S)
    procedure DownloadResults(dLines: OcvGpuMat; hLines, hVotes: OcvMat); virtual; cdecl; abstract;
    procedure SetThreshold(v: Integer); virtual; cdecl; abstract;
    procedure SetMaxLines(v: Integer); virtual; cdecl; abstract;
  end;

  OcvCudaHoughSegment = class
  public
    procedure Detect(src, lines: OcvGpuMat); virtual; cdecl; abstract;
    procedure SetMinLineLength(v: Integer); virtual; cdecl; abstract;
    procedure SetMaxLineGap(v: Integer); virtual; cdecl; abstract;
    procedure SetMaxLines(v: Integer); virtual; cdecl; abstract;
    procedure SetThreshold(v: Integer); virtual; cdecl; abstract;
  end;

  OcvCudaHoughCircles = class
  public
    procedure Detect(src, circles: OcvGpuMat); virtual; cdecl; abstract;
    procedure SetCannyThreshold(v: Integer); virtual; cdecl; abstract;
    procedure SetVotesThreshold(v: Integer); virtual; cdecl; abstract;
    procedure SetMinRadius(v: Integer); virtual; cdecl; abstract;
    procedure SetMaxRadius(v: Integer); virtual; cdecl; abstract;
  end;

  OcvCudaTemplateMatching = class
  public
    procedure Match(image, templ, result: OcvGpuMat); virtual; cdecl; abstract;
  end;

  /// 广义霍夫：kind=0 Ballard 1 Guil。Detect 输出 CPU Mat（positions/votes）。
  OcvCudaGeneralizedHough = class
  public
    /// templCenter 可为 nil（默认取模板中心）
    procedure SetTemplate(templ: OcvMat; templCenter: OcvMat); virtual; cdecl; abstract;
    /// positions: Nx1 CV_32FC4 (x,y,votes,scale)；votes 可为 nil
    procedure Detect(image: OcvGpuMat; positions, votes: OcvMat); virtual; cdecl; abstract;
    procedure SetCannyLowThresh(v: Integer); virtual; cdecl; abstract;
    procedure SetCannyHighThresh(v: Integer); virtual; cdecl; abstract;
    procedure SetMinDist(v: Double); virtual; cdecl; abstract;
    procedure SetDp(v: Double); virtual; cdecl; abstract;
    procedure SetMaxBufferSize(v: Integer); virtual; cdecl; abstract;
    procedure SetLevels(v: Integer); virtual; cdecl; abstract;         // 仅 Ballard
    procedure SetVotesThreshold(v: Integer); virtual; cdecl; abstract;  // 仅 Ballard
  end;

function  CreateOcvCudaImgproc: OcvCudaImgproc; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaImgproc';
procedure DestroyOcvCudaImgproc(p: OcvCudaImgproc); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaImgproc';
function  CreateOcvCudaClahe(clipLimit: Double; tilesX, tilesY: Integer): OcvCudaClahe; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaClahe';
procedure DestroyOcvCudaClahe(p: OcvCudaClahe); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaClahe';
function  CreateOcvCudaCanny(lowThresh, highThresh: Double; apertureSize, L2gradient: Integer): OcvCudaCanny; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaCanny';
procedure DestroyOcvCudaCanny(p: OcvCudaCanny); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaCanny';
function  CreateOcvCudaHoughLines(rho, theta: Single; threshold, doSort, maxLines: Integer): OcvCudaHoughLines; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaHoughLines';
procedure DestroyOcvCudaHoughLines(p: OcvCudaHoughLines); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaHoughLines';
function  CreateOcvCudaHoughSegment(rho, theta: Single; minLineLength, maxLineGap, maxLines: Integer): OcvCudaHoughSegment; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaHoughSegment';
procedure DestroyOcvCudaHoughSegment(p: OcvCudaHoughSegment); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaHoughSegment';
function  CreateOcvCudaHoughCircles(dp, minDist: Single; cannyThreshold, votesThreshold, minRadius, maxRadius: Integer): OcvCudaHoughCircles; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaHoughCircles';
procedure DestroyOcvCudaHoughCircles(p: OcvCudaHoughCircles); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaHoughCircles';
function  CreateOcvCudaTemplateMatching(srcType, method, blockSize: Integer): OcvCudaTemplateMatching; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaTemplateMatching';
procedure DestroyOcvCudaTemplateMatching(p: OcvCudaTemplateMatching); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaTemplateMatching';
function  CreateOcvCudaGeneralizedHough(kind: Integer): OcvCudaGeneralizedHough; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaGeneralizedHough';
procedure DestroyOcvCudaGeneralizedHough(p: OcvCudaGeneralizedHough); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaGeneralizedHough';

//==============================================================================
//  cudastereo —— 立体匹配
//==============================================================================
type
  /// BM 立体匹配；输入要求 CV_8UC1 左右图（尺寸对齐）
  OcvCudaStereoBM = class
  public
    procedure Compute(left, right, disparity: OcvGpuMat); virtual; cdecl; abstract;
    function  GetNumDisparities: Integer; virtual; cdecl; abstract;
    procedure SetNumDisparities(v: Integer); virtual; cdecl; abstract;
    function  GetBlockSize: Integer; virtual; cdecl; abstract;
    procedure SetBlockSize(v: Integer); virtual; cdecl; abstract;
  end;

  /// 置信传播立体匹配；ComputeData 需自供 msg_type 代价图（cols*ndisp, rows）
  OcvCudaStereoBP = class
  public
    procedure Compute(left, right, disparity: OcvGpuMat); virtual; cdecl; abstract;
    procedure ComputeData(data, disparity: OcvGpuMat); virtual; cdecl; abstract;
    function  GetNumIters: Integer; virtual; cdecl; abstract;
    procedure SetNumIters(v: Integer); virtual; cdecl; abstract;
    function  GetNumLevels: Integer; virtual; cdecl; abstract;
    procedure SetNumLevels(v: Integer); virtual; cdecl; abstract;
    function  GetMaxDataTerm: Double; virtual; cdecl; abstract;
    procedure SetMaxDataTerm(v: Double); virtual; cdecl; abstract;
    function  GetDataWeight: Double; virtual; cdecl; abstract;
    procedure SetDataWeight(v: Double); virtual; cdecl; abstract;
    function  GetMaxDiscTerm: Double; virtual; cdecl; abstract;
    procedure SetMaxDiscTerm(v: Double); virtual; cdecl; abstract;
    function  GetDiscSingleJump: Double; virtual; cdecl; abstract;
    procedure SetDiscSingleJump(v: Double); virtual; cdecl; abstract;
    function  GetMsgType: Integer; virtual; cdecl; abstract;   // CV_16SC1 或 CV_32FC1
    procedure SetMsgType(v: Integer); virtual; cdecl; abstract;
  end;

  /// 常量空间置信传播（含 BP 全部方法 + CSBP 专有 4 个）
  OcvCudaStereoCSBP = class
  public
    procedure Compute(left, right, disparity: OcvGpuMat); virtual; cdecl; abstract;
    procedure ComputeData(data, disparity: OcvGpuMat); virtual; cdecl; abstract;
    function  GetNumIters: Integer; virtual; cdecl; abstract;
    procedure SetNumIters(v: Integer); virtual; cdecl; abstract;
    function  GetNumLevels: Integer; virtual; cdecl; abstract;
    procedure SetNumLevels(v: Integer); virtual; cdecl; abstract;
    function  GetMaxDataTerm: Double; virtual; cdecl; abstract;
    procedure SetMaxDataTerm(v: Double); virtual; cdecl; abstract;
    function  GetDataWeight: Double; virtual; cdecl; abstract;
    procedure SetDataWeight(v: Double); virtual; cdecl; abstract;
    function  GetMaxDiscTerm: Double; virtual; cdecl; abstract;
    procedure SetMaxDiscTerm(v: Double); virtual; cdecl; abstract;
    function  GetDiscSingleJump: Double; virtual; cdecl; abstract;
    procedure SetDiscSingleJump(v: Double); virtual; cdecl; abstract;
    function  GetMsgType: Integer; virtual; cdecl; abstract;
    procedure SetMsgType(v: Integer); virtual; cdecl; abstract;
    function  GetNrPlane: Integer; virtual; cdecl; abstract;
    procedure SetNrPlane(v: Integer); virtual; cdecl; abstract;
    function  GetUseLocalInitDataCost: Integer; virtual; cdecl; abstract;
    procedure SetUseLocalInitDataCost(v: Integer); virtual; cdecl; abstract;
  end;

  /// SGBM；输出 16SC1 视差（4 个小数位）
  OcvCudaStereoSGM = class
  public
    procedure Compute(left, right, disparity: OcvGpuMat); virtual; cdecl; abstract;
  end;

  /// 视差图联合双边滤波细化
  OcvCudaDispBilateralFilter = class
  public
    /// disparity: 8UC1/16SC1；image: 8UC1/8UC3 引导图
    procedure Apply(disparity, image, dst: OcvGpuMat); virtual; cdecl; abstract;
    function  GetNumDisparities: Integer; virtual; cdecl; abstract;
    procedure SetNumDisparities(v: Integer); virtual; cdecl; abstract;
    function  GetRadius: Integer; virtual; cdecl; abstract;
    procedure SetRadius(v: Integer); virtual; cdecl; abstract;
    function  GetNumIters: Integer; virtual; cdecl; abstract;
    procedure SetNumIters(v: Integer); virtual; cdecl; abstract;
    function  GetEdgeThreshold: Double; virtual; cdecl; abstract;
    procedure SetEdgeThreshold(v: Double); virtual; cdecl; abstract;
    function  GetMaxDiscThreshold: Double; virtual; cdecl; abstract;
    procedure SetMaxDiscThreshold(v: Double); virtual; cdecl; abstract;
    function  GetSigmaRange: Double; virtual; cdecl; abstract;
    procedure SetSigmaRange(v: Double); virtual; cdecl; abstract;
  end;

function  CreateOcvCudaStereoBM(numDisparities, blockSize: Integer): OcvCudaStereoBM; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaStereoBM';
procedure DestroyOcvCudaStereoBM(p: OcvCudaStereoBM); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaStereoBM';
function  CreateOcvCudaStereoBP(ndisp, iters, levels, msgType: Integer): OcvCudaStereoBP; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaStereoBP';
procedure DestroyOcvCudaStereoBP(p: OcvCudaStereoBP); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaStereoBP';
function  CreateOcvCudaStereoCSBP(ndisp, iters, levels, nrPlane, msgType: Integer): OcvCudaStereoCSBP; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaStereoCSBP';
procedure DestroyOcvCudaStereoCSBP(p: OcvCudaStereoCSBP); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaStereoCSBP';
function  CreateOcvCudaStereoSGM(minDisparity, numDisparities, P1, P2, uniquenessRatio, mode: Integer): OcvCudaStereoSGM; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaStereoSGM';
procedure DestroyOcvCudaStereoSGM(p: OcvCudaStereoSGM); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaStereoSGM';
function  CreateOcvCudaDispBilateralFilter(ndisp, radius, iters: Integer): OcvCudaDispBilateralFilter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaDispBilateralFilter';
procedure DestroyOcvCudaDispBilateralFilter(p: OcvCudaDispBilateralFilter); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaDispBilateralFilter';

/// 用启发式推荐 BP 参数（写入 ndisp/iters/levels）
procedure cv4d_CudaStereoEstimateParamsBP(width, height: Integer; ndisp, iters, levels: PInteger); cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_CudaStereoEstimateParamsBP';
procedure cv4d_CudaStereoEstimateParamsCSBP(width, height: Integer; ndisp, iters, levels, nrPlane: PInteger); cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_CudaStereoEstimateParamsCSBP';
/// 视差 -> 3D 重投影；Q 为 CPU 4x4 矩阵；dstCn=3 或 4
procedure cv4d_CudaStereoReprojectTo3D(disp: OcvGpuMat; Q: OcvMat; dstCn: Integer; xyzw: OcvGpuMat); cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_CudaStereoReprojectTo3D';
/// 视差图上色（输出 BGRA CV_8UC4）
procedure cv4d_CudaStereoDrawColorDisp(disp, dst: OcvGpuMat; ndisp: Integer); cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_CudaStereoDrawColorDisp';

//==============================================================================
//  cudaoptflow —— 光流
//==============================================================================
type
  /// Brox 稠密光流；flow 输出 CV_32FC2
  OcvCudaBroxOpticalFlow = class
  public
    procedure Calc(i0, i1, flow: OcvGpuMat); virtual; cdecl; abstract;
    function  GetFlowSmoothness: Double; virtual; cdecl; abstract;
    procedure SetFlowSmoothness(v: Double); virtual; cdecl; abstract;
    function  GetGradientConstancyImportance: Double; virtual; cdecl; abstract;
    procedure SetGradientConstancyImportance(v: Double); virtual; cdecl; abstract;
    function  GetPyramidScaleFactor: Double; virtual; cdecl; abstract;
    procedure SetPyramidScaleFactor(v: Double); virtual; cdecl; abstract;
    function  GetInnerIterations: Integer; virtual; cdecl; abstract;
    procedure SetInnerIterations(v: Integer); virtual; cdecl; abstract;
    function  GetOuterIterations: Integer; virtual; cdecl; abstract;
    procedure SetOuterIterations(v: Integer); virtual; cdecl; abstract;
    function  GetSolverIterations: Integer; virtual; cdecl; abstract;
    procedure SetSolverIterations(v: Integer); virtual; cdecl; abstract;
  end;

  /// 稀疏 LK：prevPts 传入，nextPts/status/err 输出（status: 1=找到 0=丢失）
  OcvCudaSparsePyrLK = class
  public
    procedure Calc(prevImg, nextImg, prevPts, nextPts, status, err: OcvGpuMat); virtual; cdecl; abstract;
    function  GetWinSizeW: Integer; virtual; cdecl; abstract;
    function  GetWinSizeH: Integer; virtual; cdecl; abstract;
    function  GetMaxLevel: Integer; virtual; cdecl; abstract;
    procedure SetMaxLevel(v: Integer); virtual; cdecl; abstract;
    function  GetNumIters: Integer; virtual; cdecl; abstract;
    procedure SetNumIters(v: Integer); virtual; cdecl; abstract;
    function  GetUseInitialFlow: Integer; virtual; cdecl; abstract;
    procedure SetUseInitialFlow(v: Integer); virtual; cdecl; abstract;
  end;

  /// 稠密 LK
  OcvCudaDensePyrLK = class
  public
    procedure Calc(i0, i1, flow: OcvGpuMat); virtual; cdecl; abstract;
    function  GetWinSizeW: Integer; virtual; cdecl; abstract;
    function  GetWinSizeH: Integer; virtual; cdecl; abstract;
    function  GetMaxLevel: Integer; virtual; cdecl; abstract;
    procedure SetMaxLevel(v: Integer); virtual; cdecl; abstract;
    function  GetNumIters: Integer; virtual; cdecl; abstract;
    procedure SetNumIters(v: Integer); virtual; cdecl; abstract;
    function  GetUseInitialFlow: Integer; virtual; cdecl; abstract;
    procedure SetUseInitialFlow(v: Integer); virtual; cdecl; abstract;
  end;

  /// Farneback 稠密光流
  OcvCudaFarneback = class
  public
    procedure Calc(i0, i1, flow: OcvGpuMat); virtual; cdecl; abstract;
    function  GetNumLevels: Integer; virtual; cdecl; abstract;
    procedure SetNumLevels(v: Integer); virtual; cdecl; abstract;
    function  GetPyrScale: Double; virtual; cdecl; abstract;
    procedure SetPyrScale(v: Double); virtual; cdecl; abstract;
    function  GetFastPyramids: Integer; virtual; cdecl; abstract;
    procedure SetFastPyramids(v: Integer); virtual; cdecl; abstract;
    function  GetWinSize: Integer; virtual; cdecl; abstract;
    procedure SetWinSize(v: Integer); virtual; cdecl; abstract;
    function  GetNumIters: Integer; virtual; cdecl; abstract;
    procedure SetNumIters(v: Integer); virtual; cdecl; abstract;
    function  GetPolyN: Integer; virtual; cdecl; abstract;
    procedure SetPolyN(v: Integer); virtual; cdecl; abstract;
    function  GetPolySigma: Double; virtual; cdecl; abstract;
    procedure SetPolySigma(v: Double); virtual; cdecl; abstract;
    function  GetFlags: Integer; virtual; cdecl; abstract;
    procedure SetFlags(v: Integer); virtual; cdecl; abstract;
  end;

  /// Dual TVL1 稠密光流
  OcvCudaDualTVL1 = class
  public
    procedure Calc(i0, i1, flow: OcvGpuMat); virtual; cdecl; abstract;
    function  GetTau: Double; virtual; cdecl; abstract;
    procedure SetTau(v: Double); virtual; cdecl; abstract;
    function  GetLambda: Double; virtual; cdecl; abstract;
    procedure SetLambda(v: Double); virtual; cdecl; abstract;
    function  GetGamma: Double; virtual; cdecl; abstract;
    procedure SetGamma(v: Double); virtual; cdecl; abstract;
    function  GetTheta: Double; virtual; cdecl; abstract;
    procedure SetTheta(v: Double); virtual; cdecl; abstract;
    function  GetNumScales: Integer; virtual; cdecl; abstract;
    procedure SetNumScales(v: Integer); virtual; cdecl; abstract;
    function  GetNumWarps: Integer; virtual; cdecl; abstract;
    procedure SetNumWarps(v: Integer); virtual; cdecl; abstract;
    function  GetEpsilon: Double; virtual; cdecl; abstract;
    procedure SetEpsilon(v: Double); virtual; cdecl; abstract;
    function  GetNumIterations: Integer; virtual; cdecl; abstract;
    procedure SetNumIterations(v: Integer); virtual; cdecl; abstract;
    function  GetScaleStep: Double; virtual; cdecl; abstract;
    procedure SetScaleStep(v: Double); virtual; cdecl; abstract;
    function  GetUseInitialFlow: Integer; virtual; cdecl; abstract;
    procedure SetUseInitialFlow(v: Integer); virtual; cdecl; abstract;
  end;

  /// NVIDIA 硬件光流（Turing 及以上；需驱动带 nvofapi64.dll）。
  /// flow 输出 CV_16SC2 块向量（S10.5 定点），块数 = W*H / GetGridSize。
  OcvCudaNvidiaOF = class
  public
    procedure Calc(input, reference, flow: OcvGpuMat); virtual; cdecl; abstract;
    /// 块向量 -> CV_32FC2 浮点稠密向量
    procedure ConvertToFloat(flow, floatFlow: OcvGpuMat); virtual; cdecl; abstract;
    procedure CollectGarbage; virtual; cdecl; abstract;
    function  GetGridSize: Integer; virtual; cdecl; abstract;
  end;

function  CreateOcvCudaBroxOpticalFlow(alpha, gamma, scaleFactor: Double; innerIterations, outerIterations, solverIterations: Integer): OcvCudaBroxOpticalFlow; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaBroxOpticalFlow';
procedure DestroyOcvCudaBroxOpticalFlow(p: OcvCudaBroxOpticalFlow); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaBroxOpticalFlow';
function  CreateOcvCudaSparsePyrLK(winW, winH, maxLevel, iters, useInitialFlow: Integer): OcvCudaSparsePyrLK; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaSparsePyrLK';
procedure DestroyOcvCudaSparsePyrLK(p: OcvCudaSparsePyrLK); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaSparsePyrLK';
function  CreateOcvCudaDensePyrLK(winW, winH, maxLevel, iters, useInitialFlow: Integer): OcvCudaDensePyrLK; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaDensePyrLK';
procedure DestroyOcvCudaDensePyrLK(p: OcvCudaDensePyrLK); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaDensePyrLK';
function  CreateOcvCudaFarneback(numLevels: Integer; pyrScale: Double; fastPyramids, winSize, numIters, polyN: Integer; polySigma: Double; flags: Integer): OcvCudaFarneback; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaFarneback';
procedure DestroyOcvCudaFarneback(p: OcvCudaFarneback); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaFarneback';
function  CreateOcvCudaDualTVL1(tau, lambda, theta: Double; nscales, warps: Integer; epsilon: Double; iterations: Integer; scaleStep: Double; gamma: Double; useInitialFlow: Integer): OcvCudaDualTVL1; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaDualTVL1';
procedure DestroyOcvCudaDualTVL1(p: OcvCudaDualTVL1); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaDualTVL1';
/// perfPreset/outputGridSize/hintGridSize 传 NVIDIA_OF_* 枚举值；缺 nvofapi 时返回 nil
function  CreateOcvCudaNvidiaOF(width, height, perfPreset, outputGridSize, hintGridSize, temporalHints, externalHints, costBuffer, gpuId: Integer): OcvCudaNvidiaOF; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaNvidiaOF';
procedure DestroyOcvCudaNvidiaOF(p: OcvCudaNvidiaOF); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaNvidiaOF';

//==============================================================================
//  cudabgsegm —— GPU 背景建模
//==============================================================================
type
  /// MOG 高斯混合背景模型；fgmask 输出 CV_8UC1（255=前景）
  OcvCudaBGSubMOG = class
  public
    /// learningRate < 0 用默认值
    procedure Apply(image, fgmask: OcvGpuMat; learningRate: Double); virtual; cdecl; abstract;
    procedure ApplyKnown(image, knownFgMask, fgmask: OcvGpuMat; learningRate: Double); virtual; cdecl; abstract;
    procedure GetBackgroundImage(dst: OcvGpuMat); virtual; cdecl; abstract;
    function  GetHistory: Integer; virtual; cdecl; abstract;
    procedure SetHistory(v: Integer); virtual; cdecl; abstract;
    function  GetNMixtures: Integer; virtual; cdecl; abstract;
    procedure SetNMixtures(v: Integer); virtual; cdecl; abstract;
    function  GetBackgroundRatio: Double; virtual; cdecl; abstract;
    procedure SetBackgroundRatio(v: Double); virtual; cdecl; abstract;
    function  GetNoiseSigma: Double; virtual; cdecl; abstract;
    procedure SetNoiseSigma(v: Double); virtual; cdecl; abstract;
  end;

  /// MOG2（Zivkovic 改进，自适应混合数）
  OcvCudaBGSubMOG2 = class
  public
    procedure Apply(image, fgmask: OcvGpuMat; learningRate: Double); virtual; cdecl; abstract;
    procedure ApplyKnown(image, knownFgMask, fgmask: OcvGpuMat; learningRate: Double); virtual; cdecl; abstract;
    procedure GetBackgroundImage(dst: OcvGpuMat); virtual; cdecl; abstract;
    function  GetHistory: Integer; virtual; cdecl; abstract;
    procedure SetHistory(v: Integer); virtual; cdecl; abstract;
    function  GetVarThreshold: Double; virtual; cdecl; abstract;
    procedure SetVarThreshold(v: Double); virtual; cdecl; abstract;
    function  GetDetectShadows: Integer; virtual; cdecl; abstract;
    procedure SetDetectShadows(v: Integer); virtual; cdecl; abstract;
    function  GetShadowThreshold: Double; virtual; cdecl; abstract;
    procedure SetShadowThreshold(v: Double); virtual; cdecl; abstract;
  end;

function  CreateOcvCudaBGSubMOG(history, nmixtures: Integer; backgroundRatio, noiseSigma: Double): OcvCudaBGSubMOG; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaBGSubMOG';
procedure DestroyOcvCudaBGSubMOG(p: OcvCudaBGSubMOG); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaBGSubMOG';
function  CreateOcvCudaBGSubMOG2(history: Integer; varThreshold: Double; detectShadows: Integer): OcvCudaBGSubMOG2; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaBGSubMOG2';
procedure DestroyOcvCudaBGSubMOG2(p: OcvCudaBGSubMOG2); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaBGSubMOG2';

//==============================================================================
//  cudafeatures2d —— GPU 特征检测与匹配
//==============================================================================
type
  /// 角点响应（Harris / MinEigenVal）
  OcvCudaCornerness = class
  public
    procedure Compute(src, dst: OcvGpuMat); virtual; cdecl; abstract;
  end;

  /// GoodFeaturesToTrack；corners 输出 GpuMat（1 行 CV_32FC2 交错 x/y）
  OcvCudaGoodFeatures = class
  public
    /// mask 可为 nil
    procedure Detect(image, corners, mask: OcvGpuMat); virtual; cdecl; abstract;
    procedure SetMaxCorners(v: Integer); virtual; cdecl; abstract;
    procedure SetMinDistance(v: Double); virtual; cdecl; abstract;
  end;

  /// BF 匹配。KNN/Radius 结果拍平进 matches，counts[i] 为第 i 个查询项的个数。
  OcvCudaDescriptorMatcher = class
  public
    /// 1 对 1 最近邻匹配
    procedure Match(query, train: OcvGpuMat; matches: OcvDMatchVector); virtual; cdecl; abstract;
    procedure KnnMatch(query, train: OcvGpuMat; k: Integer; matches: OcvDMatchVector; counts: OcvIntVector); virtual; cdecl; abstract;
    procedure RadiusMatch(query, train: OcvGpuMat; maxDistance: Double; matches: OcvDMatchVector; counts: OcvIntVector); virtual; cdecl; abstract;
    /// 把训练描述子集合加入匹配器（集合模式，配合 Train）
    procedure AddTrain(descriptors: OcvGpuMatVector); virtual; cdecl; abstract;
    procedure Train; virtual; cdecl; abstract;
    procedure Clear; virtual; cdecl; abstract;
    function  IsEmpty: Integer; virtual; cdecl; abstract;
    function  IsMaskSupported: Integer; virtual; cdecl; abstract;
    function  GetTrainCount: Integer; virtual; cdecl; abstract;
  end;

  /// FAST 检测（同步；FAST 不算描述子）
  OcvCudaFastDetector = class
  public
    /// 检出关键点直出 CPU 容器；mask 可为 nil
    procedure Detect(image, mask: OcvGpuMat; dst: OcvKeyPointVector); virtual; cdecl; abstract;
    procedure SetThreshold(v: Integer); virtual; cdecl; abstract;
    procedure SetMaxNumPoints(v: Integer); virtual; cdecl; abstract;
    function  GetMaxNumPoints: Integer; virtual; cdecl; abstract;
    function  DescriptorSize: Integer; virtual; cdecl; abstract;
  end;

  /// ORB（检测+描述，同步：kps 直出 CPU 容器）
  OcvCudaOrb = class
  public
    procedure DetectAndCompute(image, mask: OcvGpuMat; dst: OcvKeyPointVector;
                               descriptors: OcvGpuMat); virtual; cdecl; abstract;
    procedure SetMaxFeatures(v: Integer); virtual; cdecl; abstract;
    function  GetMaxFeatures: Integer; virtual; cdecl; abstract;
    procedure SetScaleFactor(v: Double); virtual; cdecl; abstract;
    function  GetScaleFactor: Double; virtual; cdecl; abstract;
    procedure SetNLevels(v: Integer); virtual; cdecl; abstract;
    function  GetNLevels: Integer; virtual; cdecl; abstract;
    procedure SetEdgeThreshold(v: Integer); virtual; cdecl; abstract;
    function  GetEdgeThreshold: Integer; virtual; cdecl; abstract;
    procedure SetFirstLevel(v: Integer); virtual; cdecl; abstract;
    function  GetFirstLevel: Integer; virtual; cdecl; abstract;
    procedure SetWTA_K(v: Integer); virtual; cdecl; abstract;
    function  GetWTA_K: Integer; virtual; cdecl; abstract;
    procedure SetScoreType(v: Integer); virtual; cdecl; abstract;
    function  GetScoreType: Integer; virtual; cdecl; abstract;
    procedure SetPatchSize(v: Integer); virtual; cdecl; abstract;
    function  GetPatchSize: Integer; virtual; cdecl; abstract;
    procedure SetFastThreshold(v: Integer); virtual; cdecl; abstract;
    function  GetFastThreshold: Integer; virtual; cdecl; abstract;
    procedure SetBlurForDescriptor(v: Integer); virtual; cdecl; abstract;
    function  GetBlurForDescriptor: Integer; virtual; cdecl; abstract;
  end;

function  CreateOcvCudaHarrisCorner(srcType, blockSize, ksize: Integer; k: Double; borderType: Integer): OcvCudaCornerness; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaHarrisCorner';
function  CreateOcvCudaMinEigenValCorner(srcType, blockSize, ksize, borderType: Integer): OcvCudaCornerness; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaMinEigenValCorner';
procedure DestroyOcvCudaCornerness(p: OcvCudaCornerness); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaCornerness';
function  CreateOcvCudaGoodFeatures(srcType, maxCorners: Integer; qualityLevel, minDistance: Double; blockSize, useHarris: Integer; harrisK: Double): OcvCudaGoodFeatures; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaGoodFeatures';
procedure DestroyOcvCudaGoodFeatures(p: OcvCudaGoodFeatures); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaGoodFeatures';
function  CreateOcvCudaBFMatcher(normType: Integer): OcvCudaDescriptorMatcher; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaBFMatcher';
procedure DestroyOcvCudaDescriptorMatcher(p: OcvCudaDescriptorMatcher); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaDescriptorMatcher';
function  CreateOcvCudaFast(threshold, nonmaxSuppression, ttype, maxNPoints: Integer): OcvCudaFastDetector; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaFast';
procedure DestroyOcvCudaFastDetector(p: OcvCudaFastDetector); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaFastDetector';
function  CreateOcvCudaOrb(nFeatures: Integer; scaleFactor: Double; nLevels, edgeThreshold, firstLevel, wtaK, scoreType, patchSize, fastThreshold, blurForDescriptor: Integer): OcvCudaOrb; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaOrb';
procedure DestroyOcvCudaOrb(p: OcvCudaOrb); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaOrb';

//==============================================================================
//  cudaobjdetect —— GPU 目标检测
//==============================================================================
type
  /// HOG 行人检测。先 SetWinStride + UseDefaultPeopleDetector，再 DetectMultiScale。
  OcvCudaHog = class
  public
    /// 单尺度检测；found/conf 同长
    procedure Detect(img: OcvGpuMat; found: OcvPointVector; confidences: OcvDoubleVector); virtual; cdecl; abstract;
    /// 多尺度检测；rects/conf 同长
    procedure DetectMultiScale(img: OcvGpuMat; found: OcvRectVector; confidences: OcvDoubleVector); virtual; cdecl; abstract;
    /// 整图块描述子（2D 数组输出到 GpuMat）
    procedure Compute(img, descriptors: OcvGpuMat); virtual; cdecl; abstract;
    procedure UseDefaultPeopleDetector; virtual; cdecl; abstract;
    procedure SetSVMDetector(detector: OcvMat); virtual; cdecl; abstract;
    function  GetWinSigma: Double; virtual; cdecl; abstract;
    procedure SetWinSigma(v: Double); virtual; cdecl; abstract;
    function  GetL2HysThreshold: Double; virtual; cdecl; abstract;
    procedure SetL2HysThreshold(v: Double); virtual; cdecl; abstract;
    function  GetGammaCorrection: Integer; virtual; cdecl; abstract;
    procedure SetGammaCorrection(v: Integer); virtual; cdecl; abstract;
    function  GetNumLevels: Integer; virtual; cdecl; abstract;
    procedure SetNumLevels(v: Integer); virtual; cdecl; abstract;
    function  GetHitThreshold: Double; virtual; cdecl; abstract;
    procedure SetHitThreshold(v: Double); virtual; cdecl; abstract;
    function  GetWinStrideW: Integer; virtual; cdecl; abstract;
    function  GetWinStrideH: Integer; virtual; cdecl; abstract;
    procedure SetWinStride(w, h: Integer); virtual; cdecl; abstract;
    function  GetScaleFactor: Double; virtual; cdecl; abstract;
    procedure SetScaleFactor(v: Double); virtual; cdecl; abstract;
    function  GetGroupThreshold: Integer; virtual; cdecl; abstract;
    procedure SetGroupThreshold(v: Integer); virtual; cdecl; abstract;
    function  GetDescriptorSize: Integer; virtual; cdecl; abstract;
    function  GetBlockHistogramSize: Integer; virtual; cdecl; abstract;
  end;

  /// HAAR/LBP 级联。两步: DetectMultiScale(objbuf) -> Convert(rects)。
  OcvCudaCascade = class
  public
    procedure DetectMultiScale(image, objbuf: OcvGpuMat); virtual; cdecl; abstract;
    procedure Convert(objbuf: OcvGpuMat; objects: OcvRectVector); virtual; cdecl; abstract;
    procedure SetMaxObjectSize(w, h: Integer); virtual; cdecl; abstract;
    function  GetMaxObjectSizeW: Integer; virtual; cdecl; abstract;
    function  GetMaxObjectSizeH: Integer; virtual; cdecl; abstract;
    procedure SetMinObjectSize(w, h: Integer); virtual; cdecl; abstract;
    function  GetMinObjectSizeW: Integer; virtual; cdecl; abstract;
    function  GetMinObjectSizeH: Integer; virtual; cdecl; abstract;
    function  GetScaleFactor: Double; virtual; cdecl; abstract;
    procedure SetScaleFactor(v: Double); virtual; cdecl; abstract;
    function  GetMinNeighbors: Integer; virtual; cdecl; abstract;
    procedure SetMinNeighbors(v: Integer); virtual; cdecl; abstract;
    function  GetFindLargestObject: Integer; virtual; cdecl; abstract;
    procedure SetFindLargestObject(v: Integer); virtual; cdecl; abstract;
    function  GetMaxNumObjects: Integer; virtual; cdecl; abstract;
    procedure SetMaxNumObjects(v: Integer); virtual; cdecl; abstract;
    function  GetClassifierSizeW: Integer; virtual; cdecl; abstract;
    function  GetClassifierSizeH: Integer; virtual; cdecl; abstract;
  end;

function  CreateOcvCudaHog(winW, winH, blockW, blockH, strideW, strideH, cellW, cellH, nbins: Integer): OcvCudaHog; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaHog';
procedure DestroyOcvCudaHog(p: OcvCudaHog); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaHog';
function  CreateOcvCudaCascade(filename: PAnsiChar): OcvCudaCascade; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaCascade';
procedure DestroyOcvCudaCascade(p: OcvCudaCascade); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaCascade';

//==============================================================================
//  cudacodec —— GPU 视频编解码（NVDEC/NVENC）
//==============================================================================
type
  /// NVDEC 硬解。NextFrame 逐帧取 GpuMat（默认 BGR）。
  OcvCudaVideoReader = class
  public
    /// 取下一帧；1=成功 0=结束/失败
    function  NextFrame(frame: OcvGpuMat): Integer; virtual; cdecl; abstract;
    /// 只推进不取帧；1=成功 0=结束
    function  Grab: Integer; virtual; cdecl; abstract;
    function  GetWidth: Integer; virtual; cdecl; abstract;
    function  GetHeight: Integer; virtual; cdecl; abstract;
    function  GetFps: Double; virtual; cdecl; abstract;
    function  GetSurfaceFormat: Integer; virtual; cdecl; abstract;
    function  GetBitDepthMinus8: Integer; virtual; cdecl; abstract;
    function  GetValid: Integer; virtual; cdecl; abstract;
    /// 设置输出色彩格式（ColorFormat 枚举）；1=成功
    function  SetColorFormat(colorFormat: Integer): Integer; virtual; cdecl; abstract;
  end;

  /// NVENC 编码（H264/HEVC）
  OcvCudaVideoWriter = class
  public
    procedure Write(frame: OcvGpuMat); virtual; cdecl; abstract;
    procedure Release; virtual; cdecl; abstract;
  end;

function  CreateOcvCudaVideoReader(filename: PAnsiChar): OcvCudaVideoReader; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaVideoReader';
procedure DestroyOcvCudaVideoReader(p: OcvCudaVideoReader); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaVideoReader';
function  CreateOcvCudaVideoWriter(filename: PAnsiChar; width, height, codec: Integer; fps: Double; colorFormat: Integer): OcvCudaVideoWriter; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaVideoWriter';
procedure DestroyOcvCudaVideoWriter(p: OcvCudaVideoWriter); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaVideoWriter';

//==============================================================================
//  cudalegacy —— 遗留算法
//==============================================================================
type
  /// 图像金字塔（必须用 GpuMat 建金字塔）
  OcvCudaImagePyramid = class
  public
    /// 取一层；outRoi 可传 (0,0) 保持该层原尺寸
    procedure GetLayer(outImg: OcvGpuMat; outRoiW, outRoiH: Integer); virtual; cdecl; abstract;
  end;

  /// GMG 背景建模
  OcvCudaBGSubGMG = class
  public
    procedure Apply(image, fgmask: OcvGpuMat; learningRate: Double); virtual; cdecl; abstract;
    function  GetMaxFeatures: Integer; virtual; cdecl; abstract;
    procedure SetMaxFeatures(v: Integer); virtual; cdecl; abstract;
    function  GetDefaultLearningRate: Double; virtual; cdecl; abstract;
    procedure SetDefaultLearningRate(v: Double); virtual; cdecl; abstract;
    function  GetNumFrames: Integer; virtual; cdecl; abstract;
    procedure SetNumFrames(v: Integer); virtual; cdecl; abstract;
    function  GetQuantizationLevels: Integer; virtual; cdecl; abstract;
    procedure SetQuantizationLevels(v: Integer); virtual; cdecl; abstract;
    function  GetBackgroundPrior: Double; virtual; cdecl; abstract;
    procedure SetBackgroundPrior(v: Double); virtual; cdecl; abstract;
    function  GetSmoothingRadius: Integer; virtual; cdecl; abstract;
    procedure SetSmoothingRadius(v: Integer); virtual; cdecl; abstract;
    function  GetDecisionThreshold: Double; virtual; cdecl; abstract;
    procedure SetDecisionThreshold(v: Double); virtual; cdecl; abstract;
    function  GetUpdateBackgroundModel: Integer; virtual; cdecl; abstract;
    procedure SetUpdateBackgroundModel(v: Integer); virtual; cdecl; abstract;
    function  GetMinVal: Double; virtual; cdecl; abstract;
    procedure SetMinVal(v: Double); virtual; cdecl; abstract;
    function  GetMaxVal: Double; virtual; cdecl; abstract;
    procedure SetMaxVal(v: Double); virtual; cdecl; abstract;
  end;

  /// FGD 背景建模（默认参数）
  OcvCudaBGSubFGD = class
  public
    procedure Apply(image, fgmask: OcvGpuMat; learningRate: Double); virtual; cdecl; abstract;
    /// 前景连通区域（CPU Mat 数组；容器接管所有权，不要再单独销毁元素）
    procedure GetForegroundRegions(regions: OcvMatVector); virtual; cdecl; abstract;
  end;

  /// 快速块匹配光流（I0/I1 必须 CV_32FC1）
  OcvCudaFastOFBM = class
  public
    procedure Calc(i0, i1, flowx, flowy: OcvGpuMat; searchWindow, blockWindow: Integer); virtual; cdecl; abstract;
  end;

function  CreateOcvCudaImagePyramid(img: OcvGpuMat; nLayers: Integer): OcvCudaImagePyramid; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaImagePyramid';
procedure DestroyOcvCudaImagePyramid(p: OcvCudaImagePyramid); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaImagePyramid';
function  CreateOcvCudaBGSubGMG(initializationFrames: Integer; decisionThreshold: Double): OcvCudaBGSubGMG; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaBGSubGMG';
procedure DestroyOcvCudaBGSubGMG(p: OcvCudaBGSubGMG); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaBGSubGMG';
function  CreateOcvCudaBGSubFGD: OcvCudaBGSubFGD; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaBGSubFGD';
procedure DestroyOcvCudaBGSubFGD(p: OcvCudaBGSubFGD); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaBGSubFGD';
function  CreateOcvCudaFastOFBM: OcvCudaFastOFBM; cdecl; external c_strOpenCV4DelphiDllName name 'CreateOcvCudaFastOFBM';
procedure DestroyOcvCudaFastOFBM(p: OcvCudaFastOFBM); cdecl; external c_strOpenCV4DelphiDllName name 'DestroyOcvCudaFastOFBM';

/// 块匹配光流（velx/vely 输出位移，buf 为临时缓冲）
procedure cv4d_CudaLegacyCalcOpticalFlowBM(prev, curr: OcvGpuMat; blockW, blockH, shiftW, shiftH, rangeW, rangeH, usePrevious: Integer; velx, vely, buf: OcvGpuMat); cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_CudaLegacyCalcOpticalFlowBM';
/// 帧插值（fu/fv/bu/bv 为前后向光流，pos: 0=frame0 1=frame1）
procedure cv4d_CudaLegacyInterpolateFrames(f0, f1, fu, fv, bu, bv: OcvGpuMat; pos: Double; newFrame, buf: OcvGpuMat); cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_CudaLegacyInterpolateFrames';
/// 光流方向图（u/v 输入，vertex/colors 输出）
procedure cv4d_CudaLegacyNeedleMap(u, v, vertex, colors: OcvGpuMat); cdecl; external c_strOpenCV4DelphiDllName name 'cv4d_CudaLegacyNeedleMap';
// __CV4D_MODULES__

implementation

var
  {$IFDEF MSWINDOWS}
  GUtf8Buf: array[0..3] of TBytes;
  {$ELSE}
  GUtf8Buf: array[0..3] of TBytes;
  {$ENDIF}
  GUtf8Index: Integer = 0;

function cv4d_UTF8(const S: string): PAnsiChar;
var
  i: Integer;
begin
  i := GUtf8Index;
  GUtf8Index := (GUtf8Index + 1) and 3;
  GUtf8Buf[i] := TEncoding.UTF8.GetBytes(S + #0);
  Result := PAnsiChar(@GUtf8Buf[i][0]);
end;

function cv4d_String(const P: PAnsiChar): string;
begin
  if P = nil then
    Result := ''
  else
    Result := UTF8ToString(P);
end;


initialization
  Core := CreateOcvCore();
  Text := CreateOcvText();
  Shape := CreateOcvShape();
  Linemod := CreateOcvLinemod();
  OptFlow := CreateOcvOptFlow();
  Features := CreateOcvFeatures();
  Xphoto := CreateOcvXPhoto();
  Videoio := CreateOcvVideoIO();
  Video := CreateOcvVideo();
  ObjDetect := CreateOcvObjDetect();
  Intensity := CreateOcvIntensity();
  Dnn := CreateOcvDnn();
  Calib := CreateOcvCalib3D();
  ImgCodecs := CreateOcvImgCodecs();
  HighGui := CreateOcvHighGui();
  XimgProc := CreateOcvXImgProc();
  Photo := CreateOcvPhoto();
  ImgProc := CreateOcvImgProc();

end.
