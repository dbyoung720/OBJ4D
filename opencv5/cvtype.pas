//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//------------------------------------------------------------------------------
//  单元: cvtype.pas
//  说明: 常量、结构体（record）定义。类定义与 C 函数声明在 cv4d.pas 中。
//        结构体布局与 C++ 侧 ocv_common.h 中的同名 struct 严格一致（8 字节对齐）。
//        所有常量值均由 C++ 探针程序从 OpenCV 5 头文件/库中直接读取，保证准确。
//==============================================================================
unit cvtype;

{$IFDEF FPC}
  {$MODE DELPHI}
{$ENDIF}
{$A8}          // 8 字节对齐，与 MSVC 默认保持一致
{$MINENUMSIZE 4}
{$Z4}

interface

type
  //--------------------------------------------------------------------------
  // 基础结构体（与 OpenCV 一一对应）
  //--------------------------------------------------------------------------
  PPByte = ^PByte;
  PInteger2 = ^Integer;

  POcvPoint = ^TOcvPoint;
  /// cv::Point  (int32 x, y)
  TOcvPoint = record
    X, Y: Integer;
    class function New(AX, AY: Integer): TOcvPoint; static; inline;
    function Offset(const ADx, ADy: Integer): TOcvPoint; inline;
  end;

  POcvPoint2f = ^TOcvPoint2f;
  /// cv::Point2f  (float x, y)
  TOcvPoint2f = record
    X, Y: Single;
    class function New(AX, AY: Single): TOcvPoint2f; static; inline;
  end;

  POcvPoint2d = ^TOcvPoint2d;
  /// cv::Point2d  (double x, y)
  TOcvPoint2d = record
    X, Y: Double;
    class function New(AX, AY: Double): TOcvPoint2d; static; inline;
  end;

  POcvPoint3f = ^TOcvPoint3f;
  /// cv::Point3f
  TOcvPoint3f = record
    X, Y, Z: Single;
    class function New(AX, AY, AZ: Single): TOcvPoint3f; static; inline;
  end;

  POcvPoint3d = ^TOcvPoint3d;
  /// cv::Point3d
  TOcvPoint3d = record
    X, Y, Z: Double;
  end;

  POcvSize = ^TOcvSize;
  /// cv::Size  (int32 width, height)
  TOcvSize = record
    Width, Height: Integer;
    class function New(AWidth, AHeight: Integer): TOcvSize; static; inline;
    function Area: Integer; inline;
    function IsEmpty: Boolean; inline;
  end;

  POcvSize2f = ^TOcvSize2f;
  /// cv::Size2f
  TOcvSize2f = record
    Width, Height: Single;
    class function New(AWidth, AHeight: Single): TOcvSize2f; static; inline;
  end;

  POcvRect = ^TOcvRect;
  /// cv::Rect  (int32 x, y, width, height)
  TOcvRect = record
    X, Y, Width, Height: Integer;
    class function New(AX, AY, AWidth, AHeight: Integer): TOcvRect; static; inline;
    function Right: Integer; inline;
    function Bottom: Integer; inline;
    function Area: Integer; inline;
    function IsEmpty: Boolean; inline;
    function Center: TOcvPoint; inline;
  end;

  POcvRect2f = ^TOcvRect2f;
  /// cv::Rect2f
  TOcvRect2f = record
    X, Y, Width, Height: Single;
  end;

  POcvScalar = ^TOcvScalar;
  /// cv::Scalar  (4 个 double，常用于 BGR 颜色 / 4 通道值)
  TOcvScalar = record
    V0, V1, V2, V3: Double;
    class function New(AV0: Double; AV1: Double = 0; AV2: Double = 0;
                       AV3: Double = 0): TOcvScalar; static; inline;
    /// 由 B/G/R 生成（OpenCV 默认 BGR 顺序）
    class function NewBGR(AB, AG, AR: Double; AA: Double = 0): TOcvScalar; static; inline;
    /// 由灰度值生成
    class function NewGray(AV: Double): TOcvScalar; static; inline;
  end;

  /// cv::Vec3d
  TOcvVec3d = record
    V0, V1, V2: Double;
  end;

  /// cv::Vec3f
  TOcvVec3f = record
    V0, V1, V2: Single;
  end;

  /// cv::Vec4i
  TOcvVec4i = record
    V0, V1, V2, V3: Integer;
  end;

  POcvRotatedRect = ^TOcvRotatedRect;
  /// cv::RotatedRect（中心点、尺寸、旋转角）
  TOcvRotatedRect = record
    Center: TOcvPoint2f;
    Size: TOcvSize2f;
    Angle: Single;
    class function New(const ACenter: TOcvPoint2f; const ASize: TOcvSize2f;
                       AAngle: Single): TOcvRotatedRect; static; inline;
  end;

  POcvTermCriteria = ^TOcvTermCriteria;
  /// cv::TermCriteria
  TOcvTermCriteria = record
    &Type: Integer;
    MaxCount: Integer;
    Epsilon: Double;
    class function New(AType, AMaxCount: Integer; AEpsilon: Double): TOcvTermCriteria; static; inline;
  end;

  POcvKeyPoint = ^TOcvKeyPoint;
  /// cv::KeyPoint（28 字节，与 C++ 布局一致）
  TOcvKeyPoint = record
    PtX, PtY: Single;
    Size: Single;
    Angle: Single;
    Response: Single;
    Octave: Integer;
    ClassId: Integer;
  end;

  POcvDMatch = ^TOcvDMatch;
  /// cv::DMatch
  TOcvDMatch = record
    QueryIdx: Integer;
    TrainIdx: Integer;
    ImgIdx: Integer;
    Distance: Single;
  end;

  POcvKeyLine = ^TOcvKeyLine;
  /// cv::line_descriptor::KeyLine（线段特征，与 C++ 布局一致）
  TOcvKeyLine = record
    Angle: Single;
    ClassId: Integer;
    Octave: Integer;
    PtX, PtY: Single;
    Response: Single;
    Size: Single;
    StartPointX, StartPointY: Single;
    EndPointX, EndPointY: Single;
    SPointInOctaveX, SPointInOctaveY: Single;
    EPointInOctaveX, EPointInOctaveY: Single;
    LineLength: Single;
    NumOfPixels: Integer;
  end;

  POcvMoments = ^TOcvMoments;
  /// cv::Moments（24 个 double）
  TOcvMoments = record
    M00, M10, M01, M20, M11, M02, M30, M21, M12, M03: Double;
    Mu20, Mu11, Mu02, Mu30, Mu21, Mu12, Mu03: Double;
    Nu20, Nu11, Nu02, Nu30, Nu21, Nu12, Nu03: Double;
  end;

  /// LINE-MOD 特征点（cv::linemod::Feature 的内存布局）
  TOcvLinemodFeature = record
    x, y, labelId: Integer;
  end;

  /// LINE-MOD 模板头部信息（cv::linemod::Template）
  TOcvLinemodTemplate = record
    width, height, pyramidLevel, featureCount: Integer;
  end;

  /// LINE-MOD 匹配结果（cv::linemod::Match）
  TOcvLinemodMatch = record
    x, y: Integer;
    similarity: Single;
    classId: PAnsiChar;
    templateId: Integer;
  end;

const

  { ===================== bgsegm 背景分割 (2) ===================== }
  LSBP_CAMERA_MOTION_COMPENSATION_LK = 1;
  LSBP_CAMERA_MOTION_COMPENSATION_NONE = 0;

  { ===================== bioinspired 仿生视觉 (3) ===================== }
  RETINA_COLOR_BAYER                 = 2;
  RETINA_COLOR_DIAGONAL              = 1;
  RETINA_COLOR_RANDOM                = 0;

  { ===================== calib 标定 (36) ===================== }
  CALIB_CHECK_COND                   = 16777216;
  CALIB_DISABLE_SCHUR_COMPLEMENT     = 134217728;
  CALIB_FIX_ASPECT_RATIO             = 2;
  CALIB_FIX_FOCAL_LENGTH             = 16;
  CALIB_FIX_INTRINSIC                = 256;
  CALIB_FIX_K1                       = 32;
  CALIB_FIX_K2                       = 64;
  CALIB_FIX_K3                       = 128;
  CALIB_FIX_K4                       = 2048;
  CALIB_FIX_K5                       = 4096;
  CALIB_FIX_K6                       = 8192;
  CALIB_FIX_PRINCIPAL_POINT          = 4;
  CALIB_FIX_S1_S2_S3_S4              = 65536;
  CALIB_FIX_SKEW                     = 33554432;
  CALIB_FIX_TANGENT_DIST             = 2097152;
  CALIB_FIX_TAUX_TAUY                = 524288;
  CALIB_HAND_EYE_ANDREFF             = 3;
  CALIB_HAND_EYE_DANIILIDIS          = 4;
  CALIB_HAND_EYE_HORAUD              = 2;
  CALIB_HAND_EYE_PARK                = 1;
  CALIB_HAND_EYE_TSAI                = 0;
  CALIB_MODEL_FISHEYE                = 1;
  CALIB_MODEL_PINHOLE                = 0;
  CALIB_RATIONAL_MODEL               = 16384;
  CALIB_RECOMPUTE_EXTRINSIC          = 8388608;
  CALIB_ROBOT_WORLD_HAND_EYE_LI      = 1;
  CALIB_ROBOT_WORLD_HAND_EYE_SHAH    = 0;
  CALIB_SAME_FOCAL_LENGTH            = 512;
  CALIB_STEREO_REGISTRATION          = 67108864;
  CALIB_THIN_PRISM_MODEL             = 32768;
  CALIB_TILTED_MODEL                 = 262144;
  CALIB_USE_EXTRINSIC_GUESS          = 4194304;
  CALIB_USE_LU                       = 131072;
  CALIB_USE_QR                       = 1048576;
  CALIB_ZERO_DISPARITY               = 1024;
  CALIB_ZERO_TANGENT_DIST            = 8;

  { ===================== core 核心 (102) ===================== }
  ACCESS_RW                          = 50331648;
  ALGO_HINT_ACCURATE                 = 1;
  ALGO_HINT_APPROX                   = 2;
  ALGO_HINT_DEFAULT                  = 0;
  BORDER_CONSTANT                    = 0;
  BORDER_DEFAULT                     = 4;
  BORDER_ISOLATED                    = 16;
  BORDER_REFLECT                     = 2;
  BORDER_REFLECT101                  = 4;
  BORDER_REFLECT_101                 = 4;
  BORDER_REPLICATE                   = 1;
  BORDER_TRANSPARENT                 = 5;
  BORDER_WRAP                        = 3;
  CMP_GE                             = 2;
  CMP_GT                             = 1;
  CMP_LE                             = 4;
  CMP_LT                             = 3;
  CMP_NE                             = 5;
  COUNT                              = 1;
  COVAR_COLS                         = 16;
  COVAR_NORMAL                       = 1;
  COVAR_ROWS                         = 8;
  COVAR_SCALE                        = 4;
  COVAR_SCRAMBLED                    = 0;
  COVAR_USE_AVG                      = 2;
  DATA_LAYOUT_BLOCK                  = 7;
  DATA_LAYOUT_NCDHW                  = 3;
  DATA_LAYOUT_NCHW                   = 2;
  DATA_LAYOUT_ND                     = 1;
  DATA_LAYOUT_NDHWC                  = 5;
  DATA_LAYOUT_NHWC                   = 4;
  DATA_LAYOUT_PLANAR                 = 6;
  DATA_LAYOUT_UNKNOWN                = 0;
  DCT_INVERSE                        = 1;
  DCT_ROWS                           = 4;
  DECOMP_CHOLESKY                    = 3;
  DECOMP_EIG                         = 2;
  DECOMP_LU                          = 0;
  DECOMP_NORMAL                      = 16;
  DECOMP_QR                          = 4;
  DECOMP_SVD                         = 1;
  DFT_COMPLEX_INPUT                  = 64;
  DFT_COMPLEX_OUTPUT                 = 16;
  DFT_INVERSE                        = 1;
  DFT_REAL_OUTPUT                    = 32;
  DFT_ROWS                           = 4;
  DFT_SCALE                          = 2;
  DNN_LAYOUT_BLOCK                   = 7;
  DNN_LAYOUT_NCDHW                   = 3;
  DNN_LAYOUT_NCHW                    = 2;
  DNN_LAYOUT_ND                      = 1;
  DNN_LAYOUT_NDHWC                   = 5;
  DNN_LAYOUT_NHWC                    = 4;
  DNN_LAYOUT_PLANAR                  = 6;
  DNN_LAYOUT_UNKNOWN                 = 0;
  EPS                                = 2;
  GEMM_2_T                           = 2;
  GEMM_3_T                           = 4;
  KMEANS_PP_CENTERS                  = 2;
  KMEANS_RANDOM_CENTERS              = 0;
  KMEANS_USE_INITIAL_LABELS          = 1;
  MAX_ITER                           = 1;
  NORM_HAMMING                       = 6;
  NORM_HAMMING2                      = 7;
  NORM_INF                           = 1;
  NORM_L1                            = 2;
  NORM_L2                            = 4;
  NORM_L2SQR                         = 5;
  NORM_MINMAX                        = 32;
  NORM_RELATIVE                      = 8;
  NORM_TYPE_MASK                     = 7;
  REDUCE_AVG                         = 1;
  REDUCE_L1                          = 6;
  REDUCE_L2                          = 7;
  REDUCE_LOG_SUM                     = 8;
  REDUCE_LOG_SUM_EXP                 = 9;
  REDUCE_MAX                         = 2;
  REDUCE_MIN                         = 3;
  REDUCE_PROD                        = 5;
  REDUCE_SUM2                        = 4;
  ROTATE_180                         = 1;
  ROTATE_90_CLOCKWISE                = 0;
  ROTATE_90_COUNTERCLOCKWISE         = 2;
  SOLVELP_LOST                       = -3;
  SOLVELP_MULTI                      = 1;
  SOLVELP_SINGLE                     = 0;
  SOLVELP_UNBOUNDED                  = -2;
  SOLVELP_UNFEASIBLE                 = -1;
  SORT_ASCENDING                     = 0;
  SORT_DESCENDING                    = 16;
  SORT_EVERY_COLUMN                  = 1;
  TEST_CUSTOM                        = 0;
  TEST_EQ                            = 1;
  TEST_GE                            = 5;
  TEST_GT                            = 6;
  TEST_LE                            = 3;
  TEST_LT                            = 4;
  TEST_NE                            = 2;
  USAGE_ALLOCATE_DEVICE_MEMORY       = 2;
  USAGE_ALLOCATE_HOST_MEMORY         = 1;
  USAGE_ALLOCATE_SHARED_MEMORY       = 4;
  USAGE_DEFAULT                      = 0;

  { ===================== dnn 深度学习 (40) ===================== }
  DNN_ARG_CONST                      = 1;
  DNN_ARG_EMPTY                      = 0;
  DNN_ARG_INPUT                      = 2;
  DNN_ARG_OUTPUT                     = 3;
  DNN_ARG_PATTERN                    = 5;
  DNN_ARG_TEMP                       = 4;
  DNN_BACKEND_CANN                   = 8;
  DNN_BACKEND_CUDA                   = 5;
  DNN_BACKEND_DEFAULT                = 0;
  DNN_BACKEND_INFERENCE_ENGINE       = 2;
  DNN_BACKEND_OPENCV                 = 3;
  DNN_BACKEND_TIMVX                  = 7;
  DNN_BACKEND_VKCOM                  = 4;
  DNN_BACKEND_WEBNN                  = 6;
  DNN_MODEL_GENERIC                  = 0;
  DNN_MODEL_ONNX                     = 1;
  DNN_MODEL_TFLITE                   = 2;
  DNN_PMODE_CROP_CENTER              = 1;
  DNN_PMODE_LETTERBOX                = 2;
  DNN_PMODE_NULL                     = 0;
  DNN_PROFILE_DETAILED               = 2;
  DNN_PROFILE_NONE                   = 0;
  DNN_PROFILE_SUMMARY                = 1;
  DNN_TARGET_CPU                     = 0;
  DNN_TARGET_CPU_FP16                = 10;
  DNN_TARGET_CUDA                    = 6;
  DNN_TARGET_CUDA_FP16               = 7;
  DNN_TARGET_FPGA                    = 5;
  DNN_TARGET_HDDL                    = 8;
  DNN_TARGET_MYRIAD                  = 3;
  DNN_TARGET_NPU                     = 9;
  DNN_TARGET_OPENCL                  = 1;
  DNN_TARGET_OPENCL_FP16             = 2;
  DNN_TARGET_VULKAN                  = 4;
  DNN_TRACE_ALL                      = 1;
  DNN_TRACE_NONE                     = 0;
  DNN_TRACE_OP                       = 2;
  ENGINE_AUTO                        = 0;
  ENGINE_OPENCV                      = 1;
  ENGINE_ORT                         = 2;

  { ===================== features 特征 (8) ===================== }
  FAST_SCORE                         = 1;
  HARRIS_SCORE                       = 0;
  LG_ALIKED                          = 0;
  LG_DISK                            = 1;
  THRESHOLD                          = 10000;
  TYPE_5_8                           = 0;
  TYPE_7_12                          = 1;
  TYPE_9_16                          = 2;

  { ===================== flann 快速近邻 (11) ===================== }
  FLANN_INDEX_TYPE_16S               = 3;
  FLANN_INDEX_TYPE_16U               = 2;
  FLANN_INDEX_TYPE_32F               = 5;
  FLANN_INDEX_TYPE_32S               = 4;
  FLANN_INDEX_TYPE_64F               = 6;
  FLANN_INDEX_TYPE_8S                = 1;
  FLANN_INDEX_TYPE_8U                = 0;
  FLANN_INDEX_TYPE_ALGORITHM         = 9;
  FLANN_INDEX_TYPE_BOOL              = 8;
  FLANN_INDEX_TYPE_STRING            = 7;
  LAST_VALUE_FLANN_INDEX_TYPE        = 9;

  { ===================== geometry 几何 (36) ===================== }
  DIST_C                             = 3;
  DIST_FAIR                          = 5;
  DIST_HUBER                         = 7;
  DIST_L1                            = 1;
  DIST_L12                           = 4;
  DIST_L2                            = 2;
  DIST_USER                          = -1;
  DIST_WELSCH                        = 6;
  FM_8POINT                          = 2;
  FM_LMEDS                           = 4;
  FM_RANSAC                          = 8;
  INTERSECT_FULL                     = 2;
  INTERSECT_NONE                     = 0;
  INTERSECT_PARTIAL                  = 1;
  LOCAL_OPTIM_GC                     = 3;
  RANSAC                             = 8;
  RHO                                = 16;
  SAC_METHOD_RANSAC                  = 0;
  SAC_MODEL_PLANE                    = 0;
  SAC_MODEL_SPHERE                   = 1;
  SAMPLING_PROSAC                    = 3;
  SOLVEPNP_AP3P                      = 3;
  SOLVEPNP_EPNP                      = 1;
  SOLVEPNP_IPPE                      = 4;
  SOLVEPNP_IPPE_SQUARE               = 5;
  SOLVEPNP_ITERATIVE                 = 0;
  SOLVEPNP_MAX_COUNT                 = 7;
  SOLVEPNP_P3P                       = 2;
  SOLVEPNP_SQPNP                     = 6;
  USAC_ACCURATE                      = 36;
  USAC_DEFAULT                       = 32;
  USAC_FAST                          = 35;
  USAC_FM_8PTS                       = 34;
  USAC_MAGSAC                        = 38;
  USAC_PARALLEL                      = 33;
  USAC_PROSAC                        = 37;

  { ===================== img_hash 图像哈希 (2) ===================== }
  BLOCK_MEAN_HASH_MODE_0             = 0;
  BLOCK_MEAN_HASH_MODE_1             = 1;

  { ===================== imgcodecs 图像编解码 (152) ===================== }
  IMAGE_METADATA_CICP                = 3;
  IMAGE_METADATA_EXIF                = 0;
  IMAGE_METADATA_ICCP                = 2;
  IMAGE_METADATA_MAX                 = 3;
  IMAGE_METADATA_UNKNOWN             = -1;
  IMAGE_METADATA_XMP                 = 1;
  IMREAD_ANYCOLOR                    = 4;
  IMREAD_ANYDEPTH                    = 2;
  IMREAD_COLOR                       = 1;
  IMREAD_COLOR_BGR                   = 1;
  IMREAD_COLOR_RGB                   = 256;
  IMREAD_GRAYSCALE                   = 0;
  IMREAD_IGNORE_ORIENTATION          = 128;
  IMREAD_LOAD_GDAL                   = 8;
  IMREAD_REDUCED_COLOR_2             = 17;
  IMREAD_REDUCED_COLOR_4             = 33;
  IMREAD_REDUCED_COLOR_8             = 65;
  IMREAD_REDUCED_GRAYSCALE_2         = 16;
  IMREAD_REDUCED_GRAYSCALE_4         = 32;
  IMREAD_REDUCED_GRAYSCALE_8         = 64;
  IMREAD_UNCHANGED                   = -1;
  IMWRITE_AVIF_DEPTH                 = 513;
  IMWRITE_AVIF_QUALITY               = 512;
  IMWRITE_AVIF_SPEED                 = 514;
  IMWRITE_BMP_COMPRESSION            = 768;
  IMWRITE_BMP_COMPRESSION_BITFIELDS  = 3;
  IMWRITE_BMP_COMPRESSION_RGB        = 0;
  IMWRITE_EXR_COMPRESSION            = 49;
  IMWRITE_EXR_COMPRESSION_B44        = 6;
  IMWRITE_EXR_COMPRESSION_B44A       = 7;
  IMWRITE_EXR_COMPRESSION_DWAA       = 8;
  IMWRITE_EXR_COMPRESSION_DWAB       = 9;
  IMWRITE_EXR_COMPRESSION_NO         = 0;
  IMWRITE_EXR_COMPRESSION_PIZ        = 4;
  IMWRITE_EXR_COMPRESSION_PXR24      = 5;
  IMWRITE_EXR_COMPRESSION_RLE        = 1;
  IMWRITE_EXR_COMPRESSION_ZIP        = 3;
  IMWRITE_EXR_COMPRESSION_ZIPS       = 2;
  IMWRITE_EXR_DWA_COMPRESSION_LEVEL  = 50;
  IMWRITE_EXR_TYPE                   = 48;
  IMWRITE_EXR_TYPE_FLOAT             = 2;
  IMWRITE_EXR_TYPE_HALF              = 1;
  IMWRITE_GIF_COLORTABLE             = 1029;
  IMWRITE_GIF_COLORTABLE_SIZE_128    = 7;
  IMWRITE_GIF_COLORTABLE_SIZE_16     = 4;
  IMWRITE_GIF_COLORTABLE_SIZE_256    = 8;
  IMWRITE_GIF_COLORTABLE_SIZE_32     = 5;
  IMWRITE_GIF_COLORTABLE_SIZE_64     = 6;
  IMWRITE_GIF_COLORTABLE_SIZE_8      = 3;
  IMWRITE_GIF_DITHER                 = 1027;
  IMWRITE_GIF_FAST_FLOYD_DITHER      = 2;
  IMWRITE_GIF_FAST_NO_DITHER         = 1;
  IMWRITE_GIF_LOOP                   = 1024;
  IMWRITE_GIF_QUALITY                = 1026;
  IMWRITE_GIF_SPEED                  = 1025;
  IMWRITE_GIF_TRANSPARENCY           = 1028;
  IMWRITE_HDR_COMPRESSION            = 80;
  IMWRITE_HDR_COMPRESSION_NONE       = 0;
  IMWRITE_HDR_COMPRESSION_RLE        = 1;
  IMWRITE_JPEG2000_COMPRESSION_X1000 = 272;
  IMWRITE_JPEGXL_DECODING_SPEED      = 643;
  IMWRITE_JPEGXL_DISTANCE            = 642;
  IMWRITE_JPEGXL_EFFORT              = 641;
  IMWRITE_JPEGXL_QUALITY             = 640;
  IMWRITE_JPEG_CHROMA_QUALITY        = 6;
  IMWRITE_JPEG_LUMA_QUALITY          = 5;
  IMWRITE_JPEG_OPTIMIZE              = 3;
  IMWRITE_JPEG_PROGRESSIVE           = 2;
  IMWRITE_JPEG_QUALITY               = 1;
  IMWRITE_JPEG_RST_INTERVAL          = 4;
  IMWRITE_JPEG_SAMPLING_FACTOR       = 7;
  IMWRITE_JPEG_SAMPLING_FACTOR_411   = 4264209;
  IMWRITE_JPEG_SAMPLING_FACTOR_420   = 2232593;
  IMWRITE_JPEG_SAMPLING_FACTOR_422   = 2167057;
  IMWRITE_JPEG_SAMPLING_FACTOR_440   = 1184017;
  IMWRITE_JPEG_SAMPLING_FACTOR_444   = 1118481;
  IMWRITE_PAM_FORMAT_BLACKANDWHITE   = 1;
  IMWRITE_PAM_FORMAT_GRAYSCALE       = 2;
  IMWRITE_PAM_FORMAT_GRAYSCALE_ALPHA = 3;
  IMWRITE_PAM_FORMAT_NULL            = 0;
  IMWRITE_PAM_FORMAT_RGB             = 4;
  IMWRITE_PAM_FORMAT_RGB_ALPHA       = 5;
  IMWRITE_PAM_TUPLETYPE              = 128;
  IMWRITE_PNG_ALL_FILTERS            = 248;
  IMWRITE_PNG_BILEVEL                = 18;
  IMWRITE_PNG_COMPRESSION            = 16;
  IMWRITE_PNG_FAST_FILTERS           = 56;
  IMWRITE_PNG_FILTER                 = 19;
  IMWRITE_PNG_FILTER_AVG             = 64;
  IMWRITE_PNG_FILTER_NONE            = 8;
  IMWRITE_PNG_FILTER_PAETH           = 128;
  IMWRITE_PNG_FILTER_SUB             = 16;
  IMWRITE_PNG_FILTER_UP              = 32;
  IMWRITE_PNG_STRATEGY               = 17;
  IMWRITE_PNG_STRATEGY_DEFAULT       = 0;
  IMWRITE_PNG_STRATEGY_FILTERED      = 1;
  IMWRITE_PNG_STRATEGY_FIXED         = 4;
  IMWRITE_PNG_STRATEGY_HUFFMAN_ONLY  = 2;
  IMWRITE_PNG_STRATEGY_RLE           = 3;
  IMWRITE_PNG_ZLIBBUFFER_SIZE        = 20;
  IMWRITE_PXM_BINARY                 = 32;
  IMWRITE_TIFF_COMPRESSION           = 259;
  IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE = 8;
  IMWRITE_TIFF_COMPRESSION_CCITTFAX3 = 3;
  IMWRITE_TIFF_COMPRESSION_CCITTFAX4 = 4;
  IMWRITE_TIFF_COMPRESSION_CCITTRLE  = 2;
  IMWRITE_TIFF_COMPRESSION_CCITTRLEW = 32771;
  IMWRITE_TIFF_COMPRESSION_CCITT_T4  = 3;
  IMWRITE_TIFF_COMPRESSION_CCITT_T6  = 4;
  IMWRITE_TIFF_COMPRESSION_DCS       = 32947;
  IMWRITE_TIFF_COMPRESSION_DEFLATE   = 32946;
  IMWRITE_TIFF_COMPRESSION_IT8BL     = 32898;
  IMWRITE_TIFF_COMPRESSION_IT8CTPAD  = 32895;
  IMWRITE_TIFF_COMPRESSION_IT8LW     = 32896;
  IMWRITE_TIFF_COMPRESSION_IT8MP     = 32897;
  IMWRITE_TIFF_COMPRESSION_JBIG      = 34661;
  IMWRITE_TIFF_COMPRESSION_JP2000    = 34712;
  IMWRITE_TIFF_COMPRESSION_JPEG      = 7;
  IMWRITE_TIFF_COMPRESSION_JXL       = 50002;
  IMWRITE_TIFF_COMPRESSION_LERC      = 34887;
  IMWRITE_TIFF_COMPRESSION_LEVEL     = 260;
  IMWRITE_TIFF_COMPRESSION_LZMA      = 34925;
  IMWRITE_TIFF_COMPRESSION_LZW       = 5;
  IMWRITE_TIFF_COMPRESSION_NEXT      = 32766;
  IMWRITE_TIFF_COMPRESSION_NONE      = 1;
  IMWRITE_TIFF_COMPRESSION_OJPEG     = 6;
  IMWRITE_TIFF_COMPRESSION_PACKBITS  = 32773;
  IMWRITE_TIFF_COMPRESSION_PIXARFILM = 32908;
  IMWRITE_TIFF_COMPRESSION_PIXARLOG  = 32909;
  IMWRITE_TIFF_COMPRESSION_SGILOG    = 34676;
  IMWRITE_TIFF_COMPRESSION_SGILOG24  = 34677;
  IMWRITE_TIFF_COMPRESSION_T43       = 10;
  IMWRITE_TIFF_COMPRESSION_T85       = 9;
  IMWRITE_TIFF_COMPRESSION_THUNDERSCAN = 32809;
  IMWRITE_TIFF_COMPRESSION_WEBP      = 50001;
  IMWRITE_TIFF_COMPRESSION_ZSTD      = 50000;
  IMWRITE_TIFF_PREDICTOR             = 317;
  IMWRITE_TIFF_PREDICTOR_FLOATINGPOINT = 3;
  IMWRITE_TIFF_PREDICTOR_HORIZONTAL  = 2;
  IMWRITE_TIFF_PREDICTOR_NONE        = 1;
  IMWRITE_TIFF_RESOLUTION_UNIT_CENTIMETER = 3;
  IMWRITE_TIFF_RESOLUTION_UNIT_INCH  = 2;
  IMWRITE_TIFF_RESOLUTION_UNIT_NONE  = 1;
  IMWRITE_TIFF_RESUNIT               = 256;
  IMWRITE_TIFF_ROWSPERSTRIP          = 278;
  IMWRITE_TIFF_XDPI                  = 257;
  IMWRITE_TIFF_YDPI                  = 258;
  IMWRITE_WEBP_LOSSLESS_MODE         = 65;
  IMWRITE_WEBP_LOSSLESS_OFF          = 0;
  IMWRITE_WEBP_LOSSLESS_ON           = 1;
  IMWRITE_WEBP_LOSSLESS_PRESERVE_COLOR = 2;
  IMWRITE_WEBP_QUALITY               = 64;

  { ===================== imgproc 图像处理 (334) ===================== }
  ADAPTIVE_THRESH_GAUSSIAN_C         = 1;
  ADAPTIVE_THRESH_MEAN_C             = 0;
  ALPHA_COMPOSITE_ATOP               = 9;
  ALPHA_COMPOSITE_CLEAR              = 0;
  ALPHA_COMPOSITE_DEST               = 2;
  ALPHA_COMPOSITE_DEST_ATOP          = 10;
  ALPHA_COMPOSITE_DEST_IN            = 6;
  ALPHA_COMPOSITE_DEST_OUT           = 8;
  ALPHA_COMPOSITE_DEST_OVER          = 4;
  ALPHA_COMPOSITE_IN                 = 5;
  ALPHA_COMPOSITE_OUT                = 7;
  ALPHA_COMPOSITE_OVER               = 3;
  ALPHA_COMPOSITE_PLUS               = 12;
  ALPHA_COMPOSITE_SOURCE             = 1;
  ALPHA_COMPOSITE_XOR                = 11;
  CCL_BBDT                           = 4;
  CCL_BOLELLI                        = 2;
  CCL_DEFAULT                        = -1;
  CCL_GRANA                          = 1;
  CCL_SAUF                           = 3;
  CCL_SPAGHETTI                      = 5;
  CCL_WU                             = 0;
  CC_STAT_AREA                       = 4;
  CC_STAT_HEIGHT                     = 3;
  CC_STAT_LEFT                       = 0;
  CC_STAT_MAX                        = 5;
  CC_STAT_TOP                        = 1;
  CC_STAT_WIDTH                      = 2;
  CHAIN_APPROX_NONE                  = 1;
  CHAIN_APPROX_SIMPLE                = 2;
  CHAIN_APPROX_TC89_KCOS             = 4;
  CHAIN_APPROX_TC89_L1               = 3;
  CHAIN_CODE                         = 0;
  COLORMAP_AUTUMN                    = 0;
  COLORMAP_BONE                      = 1;
  COLORMAP_CIVIDIS                   = 17;
  COLORMAP_COOL                      = 8;
  COLORMAP_DEEPGREEN                 = 21;
  COLORMAP_HOT                       = 11;
  COLORMAP_HSV                       = 9;
  COLORMAP_INFERNO                   = 14;
  COLORMAP_JET                       = 2;
  COLORMAP_MAGMA                     = 13;
  COLORMAP_OCEAN                     = 5;
  COLORMAP_PARULA                    = 12;
  COLORMAP_PINK                      = 10;
  COLORMAP_PLASMA                    = 15;
  COLORMAP_RAINBOW                   = 4;
  COLORMAP_SPRING                    = 7;
  COLORMAP_SUMMER                    = 6;
  COLORMAP_TURBO                     = 20;
  COLORMAP_TWILIGHT                  = 18;
  COLORMAP_TWILIGHT_SHIFTED          = 19;
  COLORMAP_VIRIDIS                   = 16;
  COLORMAP_WINTER                    = 3;
  COLOR_BGR2BGR555                   = 22;
  COLOR_BGR2BGR565                   = 12;
  COLOR_BGR2BGRA                     = 0;
  COLOR_BGR2GRAY                     = 6;
  COLOR_BGR2HLS                      = 52;
  COLOR_BGR2HLS_FULL                 = 68;
  COLOR_BGR2HSV                      = 40;
  COLOR_BGR2HSV_FULL                 = 66;
  COLOR_BGR2RGB                      = 4;
  COLOR_BGR2RGBA                     = 2;
  COLOR_BGR2XYZ                      = 32;
  COLOR_BGR2YUV                      = 82;
  COLOR_BGR2YUV_I420                 = 128;
  COLOR_BGR2YUV_IYUV                 = 128;
  COLOR_BGR2YUV_UYNV                 = 144;
  COLOR_BGR2YUV_UYVY                 = 144;
  COLOR_BGR2YUV_Y422                 = 144;
  COLOR_BGR2YUV_YUNV                 = 148;
  COLOR_BGR2YUV_YUY2                 = 148;
  COLOR_BGR2YUV_YUYV                 = 148;
  COLOR_BGR2YUV_YV12                 = 132;
  COLOR_BGR2YUV_YVYU                 = 150;
  COLOR_BGR5552BGR                   = 24;
  COLOR_BGR5552BGRA                  = 28;
  COLOR_BGR5552GRAY                  = 31;
  COLOR_BGR5552RGB                   = 25;
  COLOR_BGR5552RGBA                  = 29;
  COLOR_BGR5652BGR                   = 14;
  COLOR_BGR5652BGRA                  = 18;
  COLOR_BGR5652GRAY                  = 21;
  COLOR_BGR5652RGB                   = 15;
  COLOR_BGR5652RGBA                  = 19;
  COLOR_BGRA2BGR                     = 1;
  COLOR_BGRA2BGR555                  = 26;
  COLOR_BGRA2BGR565                  = 16;
  COLOR_BGRA2GRAY                    = 10;
  COLOR_BGRA2RGB                     = 3;
  COLOR_BGRA2RGBA                    = 5;
  COLOR_BGRA2YUV_I420                = 130;
  COLOR_BGRA2YUV_IYUV                = 130;
  COLOR_BGRA2YUV_UYNV                = 146;
  COLOR_BGRA2YUV_UYVY                = 146;
  COLOR_BGRA2YUV_Y422                = 146;
  COLOR_BGRA2YUV_YUNV                = 152;
  COLOR_BGRA2YUV_YUY2                = 152;
  COLOR_BGRA2YUV_YUYV                = 152;
  COLOR_BGRA2YUV_YV12                = 134;
  COLOR_BGRA2YUV_YVYU                = 154;
  COLOR_COLORCVT_MAX                 = 159;
  COLOR_GRAY2BGR                     = 8;
  COLOR_GRAY2BGR555                  = 30;
  COLOR_GRAY2BGR565                  = 20;
  COLOR_GRAY2BGRA                    = 9;
  COLOR_GRAY2RGB                     = 8;
  COLOR_GRAY2RGBA                    = 9;
  COLOR_HLS2BGR                      = 60;
  COLOR_HLS2BGR_FULL                 = 72;
  COLOR_HLS2RGB                      = 61;
  COLOR_HLS2RGB_FULL                 = 73;
  COLOR_HSV2BGR                      = 54;
  COLOR_HSV2BGR_FULL                 = 70;
  COLOR_HSV2RGB                      = 55;
  COLOR_HSV2RGB_FULL                 = 71;
  COLOR_RGB2BGR                      = 4;
  COLOR_RGB2BGR555                   = 23;
  COLOR_RGB2BGR565                   = 13;
  COLOR_RGB2BGRA                     = 2;
  COLOR_RGB2GRAY                     = 7;
  COLOR_RGB2HLS                      = 53;
  COLOR_RGB2HLS_FULL                 = 69;
  COLOR_RGB2HSV                      = 41;
  COLOR_RGB2HSV_FULL                 = 67;
  COLOR_RGB2RGBA                     = 0;
  COLOR_RGB2XYZ                      = 33;
  COLOR_RGB2YUV                      = 83;
  COLOR_RGB2YUV_I420                 = 127;
  COLOR_RGB2YUV_IYUV                 = 127;
  COLOR_RGB2YUV_UYNV                 = 143;
  COLOR_RGB2YUV_UYVY                 = 143;
  COLOR_RGB2YUV_Y422                 = 143;
  COLOR_RGB2YUV_YUNV                 = 147;
  COLOR_RGB2YUV_YUY2                 = 147;
  COLOR_RGB2YUV_YUYV                 = 147;
  COLOR_RGB2YUV_YV12                 = 131;
  COLOR_RGB2YUV_YVYU                 = 149;
  COLOR_RGBA2BGR                     = 3;
  COLOR_RGBA2BGR555                  = 27;
  COLOR_RGBA2BGR565                  = 17;
  COLOR_RGBA2BGRA                    = 5;
  COLOR_RGBA2GRAY                    = 11;
  COLOR_RGBA2RGB                     = 1;
  COLOR_RGBA2YUV_I420                = 129;
  COLOR_RGBA2YUV_IYUV                = 129;
  COLOR_RGBA2YUV_UYNV                = 145;
  COLOR_RGBA2YUV_UYVY                = 145;
  COLOR_RGBA2YUV_Y422                = 145;
  COLOR_RGBA2YUV_YUNV                = 151;
  COLOR_RGBA2YUV_YUY2                = 151;
  COLOR_RGBA2YUV_YUYV                = 151;
  COLOR_RGBA2YUV_YV12                = 133;
  COLOR_RGBA2YUV_YVYU                = 153;
  COLOR_XYZ2BGR                      = 34;
  COLOR_XYZ2RGB                      = 35;
  COLOR_YUV2BGR                      = 84;
  COLOR_YUV2BGRA_I420                = 105;
  COLOR_YUV2BGRA_IYUV                = 105;
  COLOR_YUV2BGRA_NV12                = 95;
  COLOR_YUV2BGRA_NV21                = 97;
  COLOR_YUV2BGRA_UYNV                = 112;
  COLOR_YUV2BGRA_UYVY                = 112;
  COLOR_YUV2BGRA_Y422                = 112;
  COLOR_YUV2BGRA_YUNV                = 120;
  COLOR_YUV2BGRA_YUY2                = 120;
  COLOR_YUV2BGRA_YUYV                = 120;
  COLOR_YUV2BGRA_YV12                = 103;
  COLOR_YUV2BGRA_YVYU                = 122;
  COLOR_YUV2BGR_I420                 = 101;
  COLOR_YUV2BGR_IYUV                 = 101;
  COLOR_YUV2BGR_NV12                 = 91;
  COLOR_YUV2BGR_NV21                 = 93;
  COLOR_YUV2BGR_UYNV                 = 108;
  COLOR_YUV2BGR_UYVY                 = 108;
  COLOR_YUV2BGR_Y422                 = 108;
  COLOR_YUV2BGR_YUNV                 = 116;
  COLOR_YUV2BGR_YUY2                 = 116;
  COLOR_YUV2BGR_YUYV                 = 116;
  COLOR_YUV2BGR_YV12                 = 99;
  COLOR_YUV2BGR_YVYU                 = 118;
  COLOR_YUV2GRAY_420                 = 106;
  COLOR_YUV2GRAY_I420                = 106;
  COLOR_YUV2GRAY_IYUV                = 106;
  COLOR_YUV2GRAY_NV12                = 106;
  COLOR_YUV2GRAY_NV21                = 106;
  COLOR_YUV2GRAY_UYNV                = 123;
  COLOR_YUV2GRAY_UYVY                = 123;
  COLOR_YUV2GRAY_Y422                = 123;
  COLOR_YUV2GRAY_YUNV                = 124;
  COLOR_YUV2GRAY_YUY2                = 124;
  COLOR_YUV2GRAY_YUYV                = 124;
  COLOR_YUV2GRAY_YV12                = 106;
  COLOR_YUV2GRAY_YVYU                = 124;
  COLOR_YUV2RGB                      = 85;
  COLOR_YUV2RGBA_I420                = 104;
  COLOR_YUV2RGBA_IYUV                = 104;
  COLOR_YUV2RGBA_NV12                = 94;
  COLOR_YUV2RGBA_NV21                = 96;
  COLOR_YUV2RGBA_UYNV                = 111;
  COLOR_YUV2RGBA_UYVY                = 111;
  COLOR_YUV2RGBA_Y422                = 111;
  COLOR_YUV2RGBA_YUNV                = 119;
  COLOR_YUV2RGBA_YUY2                = 119;
  COLOR_YUV2RGBA_YUYV                = 119;
  COLOR_YUV2RGBA_YV12                = 102;
  COLOR_YUV2RGBA_YVYU                = 121;
  COLOR_YUV2RGB_I420                 = 100;
  COLOR_YUV2RGB_IYUV                 = 100;
  COLOR_YUV2RGB_NV12                 = 90;
  COLOR_YUV2RGB_NV21                 = 92;
  COLOR_YUV2RGB_UYNV                 = 107;
  COLOR_YUV2RGB_UYVY                 = 107;
  COLOR_YUV2RGB_Y422                 = 107;
  COLOR_YUV2RGB_YUNV                 = 115;
  COLOR_YUV2RGB_YUY2                 = 115;
  COLOR_YUV2RGB_YUYV                 = 115;
  COLOR_YUV2RGB_YV12                 = 98;
  COLOR_YUV2RGB_YVYU                 = 117;
  CONTOURS_MATCH_I1                  = 1;
  CONTOURS_MATCH_I2                  = 2;
  CONTOURS_MATCH_I3                  = 3;
  DIST_LABEL_CCOMP                   = 0;
  DIST_LABEL_PIXEL                   = 1;
  DIST_MASK_3                        = 3;
  DIST_MASK_5                        = 5;
  DIST_MASK_PRECISE                  = 0;
  FILLED                             = -1;
  FILTER_SCHARR                      = -1;
  FLOODFILL_FIXED_RANGE              = 65536;
  FLOODFILL_MASK_ONLY                = 131072;
  FONT_HERSHEY_COMPLEX               = 3;
  FONT_HERSHEY_COMPLEX_SMALL         = 5;
  FONT_HERSHEY_DUPLEX                = 2;
  FONT_HERSHEY_PLAIN                 = 1;
  FONT_HERSHEY_SCRIPT_COMPLEX        = 7;
  FONT_HERSHEY_SCRIPT_SIMPLEX        = 6;
  FONT_HERSHEY_SIMPLEX               = 0;
  FONT_HERSHEY_TRIPLEX               = 4;
  FONT_ITALIC                        = 16;
  GC_BGD                             = 0;
  GC_EVAL                            = 2;
  GC_EVAL_FREEZE_MODEL               = 3;
  GC_FGD                             = 1;
  GC_INIT_WITH_MASK                  = 1;
  GC_INIT_WITH_RECT                  = 0;
  GC_PR_BGD                          = 2;
  GC_PR_FGD                          = 3;
  HISTCMP_BHATTACHARYYA              = 3;
  HISTCMP_CHISQR                     = 1;
  HISTCMP_CHISQR_ALT                 = 4;
  HISTCMP_CORREL                     = 0;
  HISTCMP_HELLINGER                  = 3;
  HISTCMP_INTERSECT                  = 2;
  HISTCMP_KL_DIV                     = 5;
  HOUGH_GRADIENT                     = 3;
  HOUGH_GRADIENT_ALT                 = 4;
  HOUGH_MULTI_SCALE                  = 2;
  HOUGH_PROBABILISTIC                = 1;
  HOUGH_STANDARD                     = 0;
  INTER_AREA                         = 3;
  INTER_BITS                         = 5;
  INTER_BITS2                        = 10;
  INTER_CUBIC                        = 2;
  INTER_LANCZOS4                     = 4;
  INTER_LINEAR                       = 1;
  INTER_LINEAR_EXACT                 = 5;
  INTER_MAX                          = 7;
  INTER_NEAREST                      = 0;
  INTER_NEAREST_EXACT                = 6;
  INTER_TAB_SIZE                     = 32;
  INTER_TAB_SIZE2                    = 1024;
  LINE_4                             = 4;
  LINE_8                             = 8;
  LINE_AA                            = 16;
  LINK_RUNS                          = 5;
  LSD_REFINE_ADV                     = 2;
  LSD_REFINE_NONE                    = 0;
  LSD_REFINE_STD                     = 1;
  MARKER_CROSS                       = 0;
  MARKER_DIAMOND                     = 3;
  MARKER_SQUARE                      = 4;
  MARKER_STAR                        = 2;
  MARKER_TILTED_CROSS                = 1;
  MARKER_TRIANGLE_DOWN               = 6;
  MARKER_TRIANGLE_UP                 = 5;
  MORPH_BLACKHAT                     = 6;
  MORPH_CLOSE                        = 3;
  MORPH_CROSS                        = 1;
  MORPH_DIAMOND                      = 3;
  MORPH_DILATE                       = 1;
  MORPH_ELLIPSE                      = 2;
  MORPH_ERODE                        = 0;
  MORPH_GRADIENT                     = 4;
  MORPH_HITMISS                      = 7;
  MORPH_OPEN                         = 2;
  MORPH_RECT                         = 0;
  MORPH_TOPHAT                       = 5;
  PROJ_SPHERICAL_EQRECT              = 1;
  PROJ_SPHERICAL_ORTHO               = 0;
  PUT_TEXT_ALIGN_CENTER              = 1;
  PUT_TEXT_ALIGN_LEFT                = 0;
  PUT_TEXT_ALIGN_MASK                = 3;
  PUT_TEXT_ALIGN_RIGHT               = 2;
  PUT_TEXT_ORIGIN_BL                 = 32;
  PUT_TEXT_ORIGIN_TL                 = 0;
  PUT_TEXT_WRAP                      = 128;
  RETR_CCOMP                         = 2;
  RETR_EXTERNAL                      = 0;
  RETR_FLOODFILL                     = 4;
  RETR_LIST                          = 1;
  RETR_TREE                          = 3;
  THRESH_BINARY                      = 0;
  THRESH_BINARY_INV                  = 1;
  THRESH_DRYRUN                      = 128;
  THRESH_MASK                        = 7;
  THRESH_OTSU                        = 8;
  THRESH_TOZERO                      = 3;
  THRESH_TOZERO_INV                  = 4;
  THRESH_TRIANGLE                    = 16;
  THRESH_TRUNC                       = 2;
  TM_CCOEFF                          = 4;
  TM_CCOEFF_NORMED                   = 5;
  TM_CCORR                           = 2;
  TM_CCORR_NORMED                    = 3;
  TM_SQDIFF                          = 0;
  TM_SQDIFF_NORMED                   = 1;
  WARP_FILL_OUTLIERS                 = 8;
  WARP_INVERSE_MAP                   = 16;
  WARP_POLAR_LINEAR                  = 0;
  WARP_POLAR_LOG                     = 256;
  WARP_RELATIVE_MAP                  = 32;

  { ===================== ml 机器学习 (53) ===================== }
  ANNEAL                             = 2;
  BACKPROP                           = 0;
  BATCH                              = 0;
  BRUTE_FORCE                        = 1;
  CHI2                               = 4;
  COL_SAMPLE                         = 1;
  COV_MAT_DEFAULT                    = 1;
  COV_MAT_DIAGONAL                   = 1;
  COV_MAT_GENERIC                    = 2;
  COV_MAT_SPHERICAL                  = 0;
  CUSTOM                             = -1;
  C_SVC                              = 100;
  DEFAULT_NCLUSTERS                  = 5;
  DISCRETE                           = 0;
  EPS_SVR                            = 103;
  GAUSSIAN                           = 2;
  GENTLE                             = 3;
  IDENTITY                           = 0;
  INTER                              = 5;
  KDTREE                             = 2;
  LEAKYRELU                          = 4;
  LINEAR                             = 0;
  LOGIT                              = 2;
  MINI_BATCH                         = 1;
  NO_INPUT_SCALE                     = 2;
  NO_OUTPUT_SCALE                    = 4;
  NU_SVC                             = 101;
  NU_SVR                             = 104;
  ONE_CLASS                          = 102;
  POLY                               = 1;
  PREDICT_AUTO                       = 0;
  PREDICT_MASK                       = 768;
  PREDICT_MAX_VOTE                   = 512;
  PREDICT_SUM                        = 256;
  RBF                                = 2;
  REAL                               = 1;
  REG_DISABLE                        = -1;
  REG_L1                             = 0;
  REG_L2                             = 1;
  RELU                               = 3;
  ROW_SAMPLE                         = 0;
  RPROP                              = 1;
  SIGMOID                            = 3;
  SIGMOID_SYM                        = 1;
  START_AUTO_STEP                    = 0;
  START_E_STEP                       = 1;
  START_M_STEP                       = 2;
  TEST_ERROR                         = 0;
  TRAIN_ERROR                        = 1;
  UPDATE_WEIGHTS                     = 1;
  VAR_CATEGORICAL                    = 1;
  VAR_NUMERICAL                      = 0;
  VAR_ORDERED                        = 0;

  { ===================== objdetect 目标检测 (31) ===================== }
  CALIB_CB_ACCURACY                  = 32;
  CALIB_CB_ASYMMETRIC_GRID           = 2;
  CALIB_CB_CLUSTERING                = 4;
  CALIB_CB_EXHAUSTIVE                = 16;
  CALIB_CB_FAST_CHECK                = 8;
  CALIB_CB_FILTER_QUADS              = 4;
  CALIB_CB_LARGER                    = 64;
  CALIB_CB_MARKER                    = 128;
  CALIB_CB_NORMALIZE_IMAGE           = 2;
  CALIB_CB_PLAIN                     = 256;
  CORNER_REFINE_APRILTAG             = 3;
  CORNER_REFINE_CONTOUR              = 2;
  CORNER_REFINE_NONE                 = 0;
  CORNER_REFINE_SUBPIX               = 1;
  DICT_4X4_100                       = 1;
  DICT_4X4_1000                      = 3;
  DICT_4X4_250                       = 2;
  DICT_4X4_50                        = 0;
  DICT_5X5_100                       = 5;
  DICT_5X5_1000                      = 7;
  DICT_5X5_250                       = 6;
  DICT_5X5_50                        = 4;
  DICT_6X6_100                       = 9;
  DICT_6X6_1000                      = 11;
  DICT_6X6_250                       = 10;
  DICT_6X6_50                        = 8;
  DICT_7X7_100                       = 13;
  DICT_7X7_1000                      = 15;
  DICT_7X7_250                       = 14;
  DICT_7X7_50                        = 12;
  DICT_ARUCO_ORIGINAL                = 16;

  { ===================== optflow 光流 (9) ===================== }
  GPC_DESCRIPTOR_DCT                 = 0;
  GPC_DESCRIPTOR_WHT                 = 1;
  INTERP_EPIC                        = 1;
  INTERP_GEO                         = 0;
  INTERP_RIC                         = 2;
  SR_CROSS                           = 1;
  SR_FIXED                           = 0;
  ST_BILINEAR                        = 1;
  ST_STANDART                        = 0;

  { ===================== ovis 三维渲染 (21) ===================== }
  ENTITY_AABB_WORLD                  = 2;
  ENTITY_ANIMBLEND_MODE              = 3;
  ENTITY_CAST_SHADOWS                = 4;
  ENTITY_MATERIAL                    = 0;
  ENTITY_SCALE                       = 1;
  MATERIAL_DIFFUSE                   = 4;
  MATERIAL_EMISSIVE                  = 3;
  MATERIAL_LINE_WIDTH                = 1;
  MATERIAL_OPACITY                   = 2;
  MATERIAL_POINT_SIZE                = 0;
  MATERIAL_TEXTURE                   = 5;
  MATERIAL_TEXTURE0                  = 5;
  MATERIAL_TEXTURE1                  = 6;
  MATERIAL_TEXTURE2                  = 7;
  MATERIAL_TEXTURE3                  = 8;
  SCENE_AA                           = 8;
  SCENE_INTERACTIVE                  = 2;
  SCENE_OFFSCREEN                    = 16;
  SCENE_SEPARATE                     = 1;
  SCENE_SHADOWS                      = 32;
  SCENE_SHOW_CS_CROSS                = 4;

  { ===================== photo 照片 (10) ===================== }
  INPAINT_NS                         = 0;
  INPAINT_TELEA                      = 1;
  MIXED_CLONE                        = 2;
  MIXED_CLONE_WIDE                   = 10;
  MONOCHROME_TRANSFER                = 3;
  MONOCHROME_TRANSFER_WIDE           = 11;
  NORMAL_CLONE                       = 1;
  NORMAL_CLONE_WIDE                  = 9;
  NORMCONV_FILTER                    = 2;
  RECURS_FILTER                      = 1;

  { ===================== ptcloud 点云 (13) ===================== }
  GAUSSIAN_SPLAT_ALPHA               = 12;
  GAUSSIAN_SPLAT_COV                 = 3;
  GAUSSIAN_SPLAT_POS                 = 0;
  GAUSSIAN_SPLAT_RGB                 = 9;
  GAUSSIAN_SPLAT_STRIDE              = 13;
  RASTERIZE_COMPAT_DISABLED          = 0;
  RASTERIZE_COMPAT_INVDEPTH          = 1;
  RASTERIZE_CULLING_CCW              = 2;
  RASTERIZE_CULLING_CW               = 1;
  RASTERIZE_CULLING_NONE             = 0;
  RASTERIZE_SHADING_FLAT             = 1;
  RASTERIZE_SHADING_SHADED           = 2;
  RASTERIZE_SHADING_WHITE            = 0;

  { ===================== stereo 立体视觉 (7) ===================== }
  DISP_SCALE                         = 16;
  MODE_HH                            = 1;
  MODE_HH4                           = 3;
  MODE_SGBM                          = 0;
  MODE_SGBM_3WAY                     = 2;
  PREFILTER_XSOBEL                   = 1;
  STEREO_ZERO_DISPARITY              = 1024;

  { ===================== stitching 图像拼接 (8) ===================== }
  ERR_CAMERA_PARAMS_ADJUST_FAIL      = 3;
  ERR_HOMOGRAPHY_EST_FAIL            = 2;
  ERR_NEED_MORE_IMGS                 = 1;
  PANORAMA                           = 0;
  SCANS                              = 1;
  WAVE_CORRECT_AUTO                  = 2;
  WAVE_CORRECT_HORIZ                 = 0;
  WAVE_CORRECT_VERT                  = 1;

  { ===================== structured_light 结构光 (4) ===================== }
  DECODE_3D_UNDERWORLD               = 0;
  FAPS                               = 2;
  FTP                                = 0;
  PSP                                = 1;

  { ===================== video 视频分析 (9) ===================== }
  MOTION_AFFINE                      = 2;
  MOTION_EUCLIDEAN                   = 1;
  MOTION_HOMOGRAPHY                  = 3;
  MOTION_TRANSLATION                 = 0;
  OPTFLOW_FARNEBACK_GAUSSIAN         = 256;
  OPTFLOW_LK_GET_MIN_EIGENVALS       = 8;
  PRESET_FAST                        = 1;
  PRESET_MEDIUM                      = 2;
  PRESET_ULTRAFAST                   = 0;

  { ===================== videoio 视频读写 (401) ===================== }
  CAP_ANDROID                        = 1000;
  CAP_ANY                            = 0;
  CAP_ARAVIS                         = 2100;
  CAP_AVFOUNDATION                   = 1200;
  CAP_CMU1394                        = 300;
  CAP_DC1394                         = 300;
  CAP_DSHOW                          = 700;
  CAP_FFMPEG                         = 1900;
  CAP_FIREWARE                       = 300;
  CAP_FIREWIRE                       = 300;
  CAP_GPHOTO2                        = 1700;
  CAP_GSTREAMER                      = 1800;
  CAP_IEEE1394                       = 300;
  CAP_IMAGES                         = 2000;
  CAP_INTELPERC                      = 1500;
  CAP_INTELPERC_GENERATORS_MASK      = 939524096;
  CAP_INTELPERC_IMAGE                = 3;
  CAP_INTELPERC_IMAGE_GENERATOR      = 268435456;
  CAP_INTELPERC_IR_GENERATOR         = 134217728;
  CAP_INTELPERC_IR_MAP               = 2;
  CAP_INTELPERC_UVDEPTH_MAP          = 1;
  CAP_INTEL_MFX                      = 2300;
  CAP_MSMF                           = 1400;
  CAP_OBSENSOR                       = 2600;
  CAP_OBSENSOR_BGR_IMAGE             = 1;
  CAP_OBSENSOR_DEPTH_GENERATOR       = 536870912;
  CAP_OBSENSOR_DEPTH_MAP             = 0;
  CAP_OBSENSOR_GENERATORS_MASK       = 939524096;
  CAP_OBSENSOR_IMAGE_GENERATOR       = 268435456;
  CAP_OBSENSOR_IR_GENERATOR          = 134217728;
  CAP_OBSENSOR_IR_IMAGE              = 2;
  CAP_OPENCV_MJPEG                   = 2200;
  CAP_OPENNI2                        = 1600;
  CAP_OPENNI2_ASTRA                  = 1620;
  CAP_OPENNI2_ASUS                   = 1610;
  CAP_OPENNI_BGR_IMAGE               = 5;
  CAP_OPENNI_DEPTH_GENERATOR_BASELINE = -2147483546;
  CAP_OPENNI_DEPTH_GENERATOR_FOCAL_LENGTH = -2147483545;
  CAP_OPENNI_DEPTH_GENERATOR_PRESENT = -2147483539;
  CAP_OPENNI_DEPTH_GENERATOR_REGISTRATION = -2147483544;
  CAP_OPENNI_DEPTH_GENERATOR_REGISTRATION_ON = -2147483544;
  CAP_OPENNI_DISPARITY_MAP           = 2;
  CAP_OPENNI_DISPARITY_MAP_32F       = 3;
  CAP_OPENNI_GENERATORS_MASK         = -536870912;
  CAP_OPENNI_GRAY_IMAGE              = 6;
  CAP_OPENNI_IMAGE_GENERATOR         = 1073741824;
  CAP_OPENNI_IMAGE_GENERATOR_OUTPUT_MODE = 1073741924;
  CAP_OPENNI_IR_GENERATOR            = 536870912;
  CAP_OPENNI_IR_GENERATOR_PRESENT    = 536871021;
  CAP_OPENNI_IR_IMAGE                = 7;
  CAP_OPENNI_POINT_CLOUD_MAP         = 1;
  CAP_OPENNI_QVGA_30HZ               = 3;
  CAP_OPENNI_QVGA_60HZ               = 4;
  CAP_OPENNI_SXGA_15HZ               = 1;
  CAP_OPENNI_SXGA_30HZ               = 2;
  CAP_OPENNI_VALID_DEPTH_MASK        = 4;
  CAP_PROP_APERTURE                  = 17008;
  CAP_PROP_AUDIO_BASE_INDEX          = 63;
  CAP_PROP_AUDIO_DATA_DEPTH          = 61;
  CAP_PROP_AUDIO_POS                 = 59;
  CAP_PROP_AUDIO_SAMPLES_PER_SECOND  = 62;
  CAP_PROP_AUDIO_SHIFT_NSEC          = 60;
  CAP_PROP_AUDIO_STREAM              = 58;
  CAP_PROP_AUDIO_SYNCHRONIZE         = 66;
  CAP_PROP_AUDIO_TOTAL_CHANNELS      = 64;
  CAP_PROP_AUDIO_TOTAL_STREAMS       = 65;
  CAP_PROP_AUTOFOCUS                 = 39;
  CAP_PROP_AUTO_EXPOSURE             = 21;
  CAP_PROP_AUTO_WB                   = 44;
  CAP_PROP_BACKEND                   = 42;
  CAP_PROP_BACKLIGHT                 = 32;
  CAP_PROP_BITRATE                   = 47;
  CAP_PROP_BRIGHTNESS                = 10;
  CAP_PROP_BUFFERSIZE                = 38;
  CAP_PROP_CHANNEL                   = 43;
  CAP_PROP_CODEC_EXTRADATA_INDEX     = 68;
  CAP_PROP_CODEC_PIXEL_FORMAT        = 46;
  CAP_PROP_CONTRAST                  = 11;
  CAP_PROP_CONVERT_RGB               = 16;
  CAP_PROP_DC1394_MAX                = 31;
  CAP_PROP_DC1394_MODE_AUTO          = -2;
  CAP_PROP_DC1394_MODE_MANUAL        = -3;
  CAP_PROP_DC1394_MODE_ONE_PUSH_AUTO = -1;
  CAP_PROP_DTS_DELAY                 = 72;
  CAP_PROP_EXPOSURE                  = 15;
  CAP_PROP_EXPOSUREPROGRAM           = 17009;
  CAP_PROP_FOCUS                     = 28;
  CAP_PROP_FORMAT                    = 8;
  CAP_PROP_FOURCC                    = 6;
  CAP_PROP_FPS                       = 5;
  CAP_PROP_FRAME_COUNT               = 7;
  CAP_PROP_FRAME_HEIGHT              = 4;
  CAP_PROP_FRAME_TYPE                = 69;
  CAP_PROP_FRAME_WIDTH               = 3;
  CAP_PROP_GAIN                      = 14;
  CAP_PROP_GAMMA                     = 22;
  CAP_PROP_GIGA_FRAME_HEIGHT_MAX     = 10004;
  CAP_PROP_GIGA_FRAME_OFFSET_Y       = 10002;
  CAP_PROP_GIGA_FRAME_SENS_HEIGHT    = 10006;
  CAP_PROP_GIGA_FRAME_SENS_WIDTH     = 10005;
  CAP_PROP_GIGA_FRAME_WIDTH_MAX      = 10003;
  CAP_PROP_GPHOTO2_COLLECT_MSGS      = 17005;
  CAP_PROP_GPHOTO2_FLUSH_MSGS        = 17006;
  CAP_PROP_GPHOTO2_RELOAD_CONFIG     = 17003;
  CAP_PROP_GPHOTO2_RELOAD_ON_CHANGE  = 17004;
  CAP_PROP_GPHOTO2_WIDGET_ENUMERATE  = 17002;
  CAP_PROP_GUID                      = 29;
  CAP_PROP_HUE                       = 13;
  CAP_PROP_HW_ACCELERATION           = 50;
  CAP_PROP_HW_ACCELERATION_USE_OPENCL = 52;
  CAP_PROP_HW_DEVICE                 = 51;
  CAP_PROP_IMAGES_LAST               = 19000;
  CAP_PROP_IMAGE_SEQ_START           = 73;
  CAP_PROP_INTELPERC_DEPTH_CONFIDENCE_THRESHOLD = 11005;
  CAP_PROP_INTELPERC_DEPTH_FOCAL_LENGTH_HORZ = 11006;
  CAP_PROP_INTELPERC_DEPTH_FOCAL_LENGTH_VERT = 11007;
  CAP_PROP_INTELPERC_DEPTH_LOW_CONFIDENCE_VALUE = 11003;
  CAP_PROP_INTELPERC_DEPTH_SATURATION_VALUE = 11004;
  CAP_PROP_INTELPERC_PROFILE_IDX     = 11002;
  CAP_PROP_IOS_DEVICE_EXPOSURE       = 9002;
  CAP_PROP_IOS_DEVICE_FLASH          = 9003;
  CAP_PROP_IOS_DEVICE_TORCH          = 9005;
  CAP_PROP_IOS_DEVICE_WHITEBALANCE   = 9004;
  CAP_PROP_IRIS                      = 36;
  CAP_PROP_ISO_SPEED                 = 30;
  CAP_PROP_LRF_HAS_KEY_FRAME         = 67;
  CAP_PROP_MODE                      = 9;
  CAP_PROP_MONOCHROME                = 19;
  CAP_PROP_N_THREADS                 = 70;
  CAP_PROP_OBSENSOR_COLOR_DISTORTION_K1 = 26010;
  CAP_PROP_OBSENSOR_COLOR_DISTORTION_K2 = 26011;
  CAP_PROP_OBSENSOR_COLOR_DISTORTION_K3 = 26012;
  CAP_PROP_OBSENSOR_COLOR_DISTORTION_K4 = 26013;
  CAP_PROP_OBSENSOR_COLOR_DISTORTION_K5 = 26014;
  CAP_PROP_OBSENSOR_COLOR_DISTORTION_K6 = 26015;
  CAP_PROP_OBSENSOR_COLOR_DISTORTION_P1 = 26016;
  CAP_PROP_OBSENSOR_COLOR_DISTORTION_P2 = 26017;
  CAP_PROP_OBSENSOR_DEPTH_FPS        = 26009;
  CAP_PROP_OBSENSOR_DEPTH_HEIGHT     = 26008;
  CAP_PROP_OBSENSOR_DEPTH_POS_MSEC   = 26006;
  CAP_PROP_OBSENSOR_DEPTH_WIDTH      = 26007;
  CAP_PROP_OBSENSOR_INTRINSIC_CX     = 26003;
  CAP_PROP_OBSENSOR_INTRINSIC_CY     = 26004;
  CAP_PROP_OBSENSOR_INTRINSIC_FX     = 26001;
  CAP_PROP_OBSENSOR_INTRINSIC_FY     = 26002;
  CAP_PROP_OBSENSOR_RGB_POS_MSEC     = 26005;
  CAP_PROP_OPENNI2_MIRROR            = 111;
  CAP_PROP_OPENNI2_SYNC              = 110;
  CAP_PROP_OPENNI_APPROX_FRAME_SYNC  = 105;
  CAP_PROP_OPENNI_BASELINE           = 102;
  CAP_PROP_OPENNI_CIRCLE_BUFFER      = 107;
  CAP_PROP_OPENNI_FOCAL_LENGTH       = 103;
  CAP_PROP_OPENNI_FRAME_MAX_DEPTH    = 101;
  CAP_PROP_OPENNI_GENERATOR_PRESENT  = 109;
  CAP_PROP_OPENNI_MAX_BUFFER_SIZE    = 106;
  CAP_PROP_OPENNI_MAX_TIME_DURATION  = 108;
  CAP_PROP_OPENNI_REGISTRATION       = 104;
  CAP_PROP_OPENNI_REGISTRATION_ON    = 104;
  CAP_PROP_OPEN_TIMEOUT_MSEC         = 53;
  CAP_PROP_ORIENTATION_AUTO          = 49;
  CAP_PROP_ORIENTATION_META          = 48;
  CAP_PROP_PAN                       = 33;
  CAP_PROP_POS_AVI_RATIO             = 2;
  CAP_PROP_POS_FRAMES                = 1;
  CAP_PROP_POS_MSEC                  = 0;
  CAP_PROP_PTS                       = 71;
  CAP_PROP_PVAPI_BINNINGX            = 304;
  CAP_PROP_PVAPI_BINNINGY            = 305;
  CAP_PROP_PVAPI_DECIMATIONHORIZONTAL = 302;
  CAP_PROP_PVAPI_DECIMATIONVERTICAL  = 303;
  CAP_PROP_PVAPI_FRAMESTARTTRIGGERMODE = 301;
  CAP_PROP_PVAPI_PIXELFORMAT         = 306;
  CAP_PROP_READ_TIMEOUT_MSEC         = 54;
  CAP_PROP_RECTIFICATION             = 18;
  CAP_PROP_ROLL                      = 35;
  CAP_PROP_SAR_DEN                   = 41;
  CAP_PROP_SAR_NUM                   = 40;
  CAP_PROP_SATURATION                = 12;
  CAP_PROP_SETTINGS                  = 37;
  CAP_PROP_SHARPNESS                 = 20;
  CAP_PROP_SPEED                     = 17007;
  CAP_PROP_STREAM_OPEN_TIME_USEC     = 55;
  CAP_PROP_TEMPERATURE               = 23;
  CAP_PROP_TILT                      = 34;
  CAP_PROP_TRIGGER                   = 24;
  CAP_PROP_TRIGGER_DELAY             = 25;
  CAP_PROP_UNKNOWN                   = -1;
  CAP_PROP_VIDEO_STREAM              = 57;
  CAP_PROP_VIDEO_TOTAL_CHANNELS      = 56;
  CAP_PROP_VIEWFINDER                = 17010;
  CAP_PROP_WB_TEMPERATURE            = 45;
  CAP_PROP_WHITE_BALANCE_BLUE_U      = 17;
  CAP_PROP_WHITE_BALANCE_RED_V       = 26;
  CAP_PROP_XI_ACQ_BUFFER_SIZE        = 548;
  CAP_PROP_XI_ACQ_BUFFER_SIZE_UNIT   = 549;
  CAP_PROP_XI_ACQ_FRAME_BURST_COUNT  = 499;
  CAP_PROP_XI_ACQ_TIMING_MODE        = 538;
  CAP_PROP_XI_ACQ_TRANSPORT_BUFFER_COMMIT = 552;
  CAP_PROP_XI_ACQ_TRANSPORT_BUFFER_SIZE = 550;
  CAP_PROP_XI_AEAG                   = 415;
  CAP_PROP_XI_AEAG_LEVEL             = 419;
  CAP_PROP_XI_AEAG_ROI_HEIGHT        = 442;
  CAP_PROP_XI_AEAG_ROI_OFFSET_X      = 439;
  CAP_PROP_XI_AEAG_ROI_OFFSET_Y      = 440;
  CAP_PROP_XI_AEAG_ROI_WIDTH         = 441;
  CAP_PROP_XI_AE_MAX_LIMIT           = 417;
  CAP_PROP_XI_AG_MAX_LIMIT           = 418;
  CAP_PROP_XI_APPLY_CMS              = 471;
  CAP_PROP_XI_AUTO_BANDWIDTH_CALCULATION = 573;
  CAP_PROP_XI_AUTO_WB                = 414;
  CAP_PROP_XI_AVAILABLE_BANDWIDTH    = 539;
  CAP_PROP_XI_BINNING_HORIZONTAL     = 429;
  CAP_PROP_XI_BINNING_PATTERN        = 430;
  CAP_PROP_XI_BINNING_SELECTOR       = 427;
  CAP_PROP_XI_BINNING_VERTICAL       = 428;
  CAP_PROP_XI_BPC                    = 445;
  CAP_PROP_XI_BUFFERS_QUEUE_SIZE     = 551;
  CAP_PROP_XI_BUFFER_POLICY          = 540;
  CAP_PROP_XI_CC_MATRIX_00           = 479;
  CAP_PROP_XI_CC_MATRIX_01           = 480;
  CAP_PROP_XI_CC_MATRIX_02           = 481;
  CAP_PROP_XI_CC_MATRIX_03           = 482;
  CAP_PROP_XI_CC_MATRIX_10           = 483;
  CAP_PROP_XI_CC_MATRIX_11           = 484;
  CAP_PROP_XI_CC_MATRIX_12           = 485;
  CAP_PROP_XI_CC_MATRIX_13           = 486;
  CAP_PROP_XI_CC_MATRIX_20           = 487;
  CAP_PROP_XI_CC_MATRIX_21           = 488;
  CAP_PROP_XI_CC_MATRIX_22           = 489;
  CAP_PROP_XI_CC_MATRIX_23           = 490;
  CAP_PROP_XI_CC_MATRIX_30           = 491;
  CAP_PROP_XI_CC_MATRIX_31           = 492;
  CAP_PROP_XI_CC_MATRIX_32           = 493;
  CAP_PROP_XI_CC_MATRIX_33           = 494;
  CAP_PROP_XI_CHIP_TEMP              = 468;
  CAP_PROP_XI_CMS                    = 470;
  CAP_PROP_XI_COLOR_FILTER_ARRAY     = 475;
  CAP_PROP_XI_COLUMN_FPN_CORRECTION  = 555;
  CAP_PROP_XI_COOLING                = 466;
  CAP_PROP_XI_COUNTER_SELECTOR       = 536;
  CAP_PROP_XI_COUNTER_VALUE          = 537;
  CAP_PROP_XI_DATA_FORMAT            = 401;
  CAP_PROP_XI_DEBOUNCE_EN            = 507;
  CAP_PROP_XI_DEBOUNCE_POL           = 510;
  CAP_PROP_XI_DEBOUNCE_T0            = 508;
  CAP_PROP_XI_DEBOUNCE_T1            = 509;
  CAP_PROP_XI_DEBUG_LEVEL            = 572;
  CAP_PROP_XI_DECIMATION_HORIZONTAL  = 433;
  CAP_PROP_XI_DECIMATION_PATTERN     = 434;
  CAP_PROP_XI_DECIMATION_SELECTOR    = 431;
  CAP_PROP_XI_DECIMATION_VERTICAL    = 432;
  CAP_PROP_XI_DEFAULT_CC_MATRIX      = 495;
  CAP_PROP_XI_DEVICE_MODEL_ID        = 521;
  CAP_PROP_XI_DEVICE_RESET           = 554;
  CAP_PROP_XI_DEVICE_SN              = 522;
  CAP_PROP_XI_DOWNSAMPLING_TYPE      = 426;
  CAP_PROP_XI_EXPOSURE               = 421;
  CAP_PROP_XI_EXPOSURE_BURST_COUNT   = 422;
  CAP_PROP_XI_EXP_PRIORITY           = 416;
  CAP_PROP_XI_FFS_ACCESS_KEY         = 583;
  CAP_PROP_XI_FFS_FILE_ID            = 594;
  CAP_PROP_XI_FFS_FILE_SIZE          = 580;
  CAP_PROP_XI_FRAMERATE              = 535;
  CAP_PROP_XI_FREE_FFS_SIZE          = 581;
  CAP_PROP_XI_GAIN                   = 424;
  CAP_PROP_XI_GAIN_SELECTOR          = 423;
  CAP_PROP_XI_GAMMAC                 = 477;
  CAP_PROP_XI_GAMMAY                 = 476;
  CAP_PROP_XI_GPI_LEVEL              = 408;
  CAP_PROP_XI_GPI_MODE               = 407;
  CAP_PROP_XI_GPI_SELECTOR           = 406;
  CAP_PROP_XI_GPO_MODE               = 410;
  CAP_PROP_XI_GPO_SELECTOR           = 409;
  CAP_PROP_XI_HDR                    = 559;
  CAP_PROP_XI_HDR_KNEEPOINT_COUNT    = 560;
  CAP_PROP_XI_HDR_T1                 = 561;
  CAP_PROP_XI_HDR_T2                 = 562;
  CAP_PROP_XI_HEIGHT                 = 452;
  CAP_PROP_XI_HOUS_BACK_SIDE_TEMP    = 590;
  CAP_PROP_XI_HOUS_TEMP              = 469;
  CAP_PROP_XI_HW_REVISION            = 571;
  CAP_PROP_XI_IMAGE_BLACK_LEVEL      = 565;
  CAP_PROP_XI_IMAGE_DATA_BIT_DEPTH   = 462;
  CAP_PROP_XI_IMAGE_DATA_FORMAT      = 435;
  CAP_PROP_XI_IMAGE_DATA_FORMAT_RGB32_ALPHA = 529;
  CAP_PROP_XI_IMAGE_IS_COLOR         = 474;
  CAP_PROP_XI_IMAGE_PAYLOAD_SIZE     = 530;
  CAP_PROP_XI_IS_COOLED              = 465;
  CAP_PROP_XI_IS_DEVICE_EXIST        = 547;
  CAP_PROP_XI_KNEEPOINT1             = 563;
  CAP_PROP_XI_KNEEPOINT2             = 564;
  CAP_PROP_XI_LED_MODE               = 412;
  CAP_PROP_XI_LED_SELECTOR           = 411;
  CAP_PROP_XI_LENS_APERTURE_VALUE    = 512;
  CAP_PROP_XI_LENS_FEATURE           = 518;
  CAP_PROP_XI_LENS_FEATURE_SELECTOR  = 517;
  CAP_PROP_XI_LENS_FOCAL_LENGTH      = 516;
  CAP_PROP_XI_LENS_FOCUS_DISTANCE    = 515;
  CAP_PROP_XI_LENS_FOCUS_MOVE        = 514;
  CAP_PROP_XI_LENS_FOCUS_MOVEMENT_VALUE = 513;
  CAP_PROP_XI_LENS_MODE              = 511;
  CAP_PROP_XI_LIMIT_BANDWIDTH        = 459;
  CAP_PROP_XI_LUT_EN                 = 541;
  CAP_PROP_XI_LUT_INDEX              = 542;
  CAP_PROP_XI_LUT_VALUE              = 543;
  CAP_PROP_XI_MANUAL_WB              = 413;
  CAP_PROP_XI_OFFSET_X               = 402;
  CAP_PROP_XI_OFFSET_Y               = 403;
  CAP_PROP_XI_OUTPUT_DATA_BIT_DEPTH  = 461;
  CAP_PROP_XI_OUTPUT_DATA_PACKING    = 463;
  CAP_PROP_XI_OUTPUT_DATA_PACKING_TYPE = 464;
  CAP_PROP_XI_RECENT_FRAME           = 553;
  CAP_PROP_XI_REGION_MODE            = 595;
  CAP_PROP_XI_REGION_SELECTOR        = 589;
  CAP_PROP_XI_ROW_FPN_CORRECTION     = 591;
  CAP_PROP_XI_SENSOR_BOARD_TEMP      = 596;
  CAP_PROP_XI_SENSOR_CLOCK_FREQ_HZ   = 532;
  CAP_PROP_XI_SENSOR_CLOCK_FREQ_INDEX = 533;
  CAP_PROP_XI_SENSOR_DATA_BIT_DEPTH  = 460;
  CAP_PROP_XI_SENSOR_FEATURE_SELECTOR = 585;
  CAP_PROP_XI_SENSOR_FEATURE_VALUE   = 586;
  CAP_PROP_XI_SENSOR_MODE            = 558;
  CAP_PROP_XI_SENSOR_OUTPUT_CHANNEL_COUNT = 534;
  CAP_PROP_XI_SENSOR_TAPS            = 437;
  CAP_PROP_XI_SHARPNESS              = 478;
  CAP_PROP_XI_SHUTTER_TYPE           = 436;
  CAP_PROP_XI_TARGET_TEMP            = 467;
  CAP_PROP_XI_TEST_PATTERN           = 588;
  CAP_PROP_XI_TEST_PATTERN_GENERATOR_SELECTOR = 587;
  CAP_PROP_XI_TIMEOUT                = 420;
  CAP_PROP_XI_TRANSPORT_PIXEL_FORMAT = 531;
  CAP_PROP_XI_TRG_DELAY              = 544;
  CAP_PROP_XI_TRG_SELECTOR           = 498;
  CAP_PROP_XI_TRG_SOFTWARE           = 405;
  CAP_PROP_XI_TRG_SOURCE             = 404;
  CAP_PROP_XI_TS_RST_MODE            = 545;
  CAP_PROP_XI_TS_RST_SOURCE          = 546;
  CAP_PROP_XI_USED_FFS_SIZE          = 582;
  CAP_PROP_XI_WB_KB                  = 450;
  CAP_PROP_XI_WB_KG                  = 449;
  CAP_PROP_XI_WB_KR                  = 448;
  CAP_PROP_XI_WIDTH                  = 451;
  CAP_PROP_ZOOM                      = 27;
  CAP_PVAPI                          = 800;
  CAP_PVAPI_DECIMATION_2OUTOF16      = 8;
  CAP_PVAPI_DECIMATION_2OUTOF4       = 2;
  CAP_PVAPI_DECIMATION_2OUTOF8       = 4;
  CAP_PVAPI_FSTRIGMODE_FIXEDRATE     = 3;
  CAP_PVAPI_FSTRIGMODE_SOFTWARE      = 4;
  CAP_PVAPI_FSTRIGMODE_SYNCIN1       = 1;
  CAP_PVAPI_FSTRIGMODE_SYNCIN2       = 2;
  CAP_PVAPI_PIXELFORMAT_BAYER16      = 4;
  CAP_PVAPI_PIXELFORMAT_BAYER8       = 3;
  CAP_PVAPI_PIXELFORMAT_BGR24        = 6;
  CAP_PVAPI_PIXELFORMAT_BGRA32       = 8;
  CAP_PVAPI_PIXELFORMAT_MONO16       = 2;
  CAP_PVAPI_PIXELFORMAT_RGB24        = 5;
  CAP_PVAPI_PIXELFORMAT_RGBA32       = 7;
  CAP_REALSENSE                      = 1500;
  CAP_UEYE                           = 2500;
  CAP_V4L                            = 200;
  CAP_V4L2                           = 200;
  CAP_WINRT                          = 1410;
  CAP_XIAPI                          = 1100;
  CAP_XINE                           = 2400;
  VIDEOWRITER_PRESET_FAST            = 4;
  VIDEOWRITER_PRESET_FASTER          = 3;
  VIDEOWRITER_PRESET_MEDIUM          = 5;
  VIDEOWRITER_PRESET_PLACEBO         = 9;
  VIDEOWRITER_PRESET_SLOW            = 6;
  VIDEOWRITER_PRESET_SLOWER          = 7;
  VIDEOWRITER_PRESET_SUPERFAST       = 1;
  VIDEOWRITER_PRESET_ULTRAFAST       = 0;
  VIDEOWRITER_PRESET_VERYFAST        = 2;
  VIDEOWRITER_PRESET_VERYSLOW        = 8;
  VIDEOWRITER_PROP_BITRATE           = 16;
  VIDEOWRITER_PROP_COLOR_SPACE       = 14;
  VIDEOWRITER_PROP_CRF               = 17;
  VIDEOWRITER_PROP_DEPTH             = 5;
  VIDEOWRITER_PROP_DTS_DELAY         = 13;
  VIDEOWRITER_PROP_ENABLE_ALPHA      = 15;
  VIDEOWRITER_PROP_FRAMEBYTES        = 2;
  VIDEOWRITER_PROP_GOP_SIZE          = 19;
  VIDEOWRITER_PROP_HW_ACCELERATION   = 6;
  VIDEOWRITER_PROP_HW_ACCELERATION_USE_OPENCL = 8;
  VIDEOWRITER_PROP_HW_DEVICE         = 7;
  VIDEOWRITER_PROP_IS_COLOR          = 4;
  VIDEOWRITER_PROP_KEY_FLAG          = 11;
  VIDEOWRITER_PROP_KEY_INTERVAL      = 10;
  VIDEOWRITER_PROP_NSTRIPES          = 3;
  VIDEOWRITER_PROP_PRESET            = 18;
  VIDEOWRITER_PROP_PTS               = 12;
  VIDEOWRITER_PROP_QUALITY           = 1;
  VIDEOWRITER_PROP_RAW_VIDEO         = 9;
  VIDEOWRITER_PROP_UNKNOWN           = -1;
  VIDEO_ACCELERATION_ANY             = 1;
  VIDEO_ACCELERATION_D3D11           = 2;
  VIDEO_ACCELERATION_DRM             = 5;
  VIDEO_ACCELERATION_MFX             = 4;
  VIDEO_ACCELERATION_NONE            = 0;
  VIDEO_ACCELERATION_VAAPI           = 3;

  { ===================== videostab 视频稳像 (8) ===================== }
  MM_AFFINE                          = 5;
  MM_HOMOGRAPHY                      = 6;
  MM_RIGID                           = 3;
  MM_ROTATION                        = 2;
  MM_SIMILARITY                      = 4;
  MM_TRANSLATION                     = 0;
  MM_TRANSLATION_AND_SCALE           = 1;
  MM_UNKNOWN                         = 7;

  { ===================== xfeatures2d 扩展特征 (21) ===================== }
  AGAST_5_8                          = 0;
  AGAST_7_12d                        = 1;
  AGAST_7_12s                        = 2;
  BINBOOST_128                       = 301;
  BINBOOST_256                       = 302;
  BINBOOST_64                        = 300;
  DESCRIPTOR_KAZE                    = 3;
  DESCRIPTOR_KAZE_UPRIGHT            = 2;
  DESCRIPTOR_MLDB                    = 5;
  DESCRIPTOR_MLDB_UPRIGHT            = 4;
  DIFF_CHARBONNIER                   = 3;
  DIFF_PM_G1                         = 0;
  DIFF_PM_G2                         = 1;
  DIFF_WEICKERT                      = 2;
  OAST_9_16                          = 3;
  SIZE_256_BITS                      = 101;
  SIZE_512_BITS                      = 100;
  VGG_120                            = 100;
  VGG_48                             = 103;
  VGG_64                             = 102;
  VGG_80                             = 101;

  { ===================== ximgproc 扩展图像处理 (37) ===================== }
  AM_FILTER                          = 4;
  ARO_0_45                           = 0;
  ARO_315_0                          = 3;
  ARO_315_135                        = 6;
  ARO_315_45                         = 4;
  ARO_45_135                         = 5;
  ARO_45_90                          = 1;
  ARO_90_135                         = 2;
  ARO_CTR_HOR                        = 7;
  ARO_CTR_VER                        = 8;
  BINARIZATION_NIBLACK               = 0;
  BINARIZATION_NICK                  = 3;
  BINARIZATION_SAUVOLA               = 1;
  BINARIZATION_WOLF                  = 2;
  DTF_IC                             = 1;
  DTF_NC                             = 0;
  DTF_RF                             = 2;
  FHT_ADD                            = 2;
  FHT_AVE                            = 3;
  FHT_MAX                            = 1;
  FHT_MIN                            = 0;
  GUIDED_FILTER                      = 3;
  HDO_DESKEW                         = 1;
  HDO_RAW                            = 0;
  MSLIC                              = 102;
  RO_IGNORE_BORDERS                  = 1;
  RO_STRICT                          = 0;
  SLIC                               = 100;
  SLICO                              = 101;
  THINNING_GUOHALL                   = 1;
  THINNING_ZHANGSUEN                 = 0;
  WMF_COS                            = 8;
  WMF_EXP                            = 1;
  WMF_IV1                            = 2;
  WMF_IV2                            = 4;
  WMF_JAC                            = 16;
  WMF_OFF                            = 32;

  { ===================== xobjdetect 扩展检测 (3) ===================== }
  CASCADE_DO_ROUGH_SEARCH            = 8;
  CASCADE_FIND_BIGGEST_OBJECT        = 4;
  CASCADE_SCALE_IMAGE                = 2;

  { ===================== xphoto 扩展照片 (7) ===================== }
  BM3D_STEP1                         = 1;
  BM3D_STEP2                         = 2;
  BM3D_STEPALL                       = 0;
  HAAR                               = 0;
  INPAINT_FSR_BEST                   = 1;
  INPAINT_FSR_FAST                   = 2;
  INPAINT_SHIFTMAP                   = 0;

  { ---- optflow 稠密光流 ---- }
  OPTFLOW_USE_INITIAL_FLOW           = 4;
  DIS_PRESET_ULTRAFAST               = 0;
  DIS_PRESET_FAST                    = 1;
  DIS_PRESET_MEDIUM                  = 2;

  { ---- text 文字识别 ---- }
  OCR_LEVEL_WORD                     = 0;
  OCR_LEVEL_TEXTLINE                 = 1;
  ERFILTER_NM_RGBLGrad               = 0;
  ERFILTER_NM_IHSGrad                = 1;

  { ---- stitching 图像拼接 ---- }
  STITCHER_PANORAMA                      = 0;
  STITCHER_SCANS                         = 1;
  STITCHER_OK                            = 0;
  STITCHER_ERR_NEED_MORE_IMGS            = 1;
  STITCHER_ERR_HOMOGRAPHY_EST_FAIL       = 2;
  STITCHER_ERR_CAMERA_PARAMS_ADJUST_FAIL = 3;
{ ===================== 矩阵深度 ===================== }
  CV_8U                              = 0;
  CV_8S                              = 1;
  CV_16U                             = 2;
  CV_16S                             = 3;
  CV_32S                             = 4;
  CV_32F                             = 5;
  CV_64F                             = 6;
  CV_16F                             = 7;
  CV_16BF                            = 8;

  { ===================== 矩阵类型快捷常量 ===================== }
  { 注意: OpenCV 5 的 CV_MAKETYPE 为 depth + ((cn-1) shl 5)，与 4.x 不同 }
  CV_CN_SHIFT                        = 5;
  CV_MAT_DEPTH_MASK                  = 31;
  CV_8UC1                            = 0;
  CV_8UC2                            = 32;
  CV_8UC3                            = 64;
  CV_8UC4                            = 96;
  CV_8SC1                            = 1;
  CV_8SC2                            = 33;
  CV_8SC3                            = 65;
  CV_8SC4                            = 97;
  CV_16UC1                           = 2;
  CV_16UC2                           = 34;
  CV_16UC3                           = 66;
  CV_16UC4                           = 98;
  CV_16SC1                           = 3;
  CV_16SC2                           = 35;
  CV_16SC3                           = 67;
  CV_16SC4                           = 99;
  CV_32SC1                           = 4;
  CV_32SC2                           = 36;
  CV_32SC3                           = 68;
  CV_32SC4                           = 100;
  CV_32FC1                           = 5;
  CV_32FC2                           = 37;
  CV_32FC3                           = 69;
  CV_32FC4                           = 101;
  CV_64FC1                           = 6;
  CV_64FC2                           = 38;
  CV_64FC3                           = 70;
  CV_64FC4                           = 102;
  CV_16FC1                           = 7;
  CV_16FC2                           = 39;
  CV_16FC3                           = 71;
  CV_16FC4                           = 103;
  CV_16BFC1                          = 8;
  CV_16BFC2                          = 40;
  CV_16BFC3                          = 72;
  CV_16BFC4                          = 104;

  { ===================== rgbd / LINE-MOD ===================== }
  LINEMOD_CG_WEAK_THRESHOLD      = 0;
  LINEMOD_CG_NUM_FEATURES        = 1;
  LINEMOD_CG_STRONG_THRESHOLD    = 2;
  LINEMOD_DN_DISTANCE_THRESHOLD  = 0;
  LINEMOD_DN_DIFFERENCE_THRESHOLD= 1;
  LINEMOD_DN_NUM_FEATURES        = 2;
  LINEMOD_DN_EXTRACT_THRESHOLD   = 3;

implementation

//------------------------------------------------------------------------------
// 记录类型的小工具
//------------------------------------------------------------------------------
class function TOcvPoint.New(AX, AY: Integer): TOcvPoint;
begin
  Result.X := AX;
  Result.Y := AY;
end;

function TOcvPoint.Offset(const ADx, ADy: Integer): TOcvPoint;
begin
  Result.X := X + ADx;
  Result.Y := Y + ADy;
end;

class function TOcvPoint2f.New(AX, AY: Single): TOcvPoint2f;
begin
  Result.X := AX;
  Result.Y := AY;
end;

class function TOcvPoint2d.New(AX, AY: Double): TOcvPoint2d;
begin
  Result.X := AX;
  Result.Y := AY;
end;

class function TOcvPoint3f.New(AX, AY, AZ: Single): TOcvPoint3f;
begin
  Result.X := AX;
  Result.Y := AY;
  Result.Z := AZ;
end;

class function TOcvSize.New(AWidth, AHeight: Integer): TOcvSize;
begin
  Result.Width := AWidth;
  Result.Height := AHeight;
end;

function TOcvSize.Area: Integer;
begin
  Result := Width * Height;
end;

function TOcvSize.IsEmpty: Boolean;
begin
  Result := (Width <= 0) or (Height <= 0);
end;

class function TOcvSize2f.New(AWidth, AHeight: Single): TOcvSize2f;
begin
  Result.Width := AWidth;
  Result.Height := AHeight;
end;

class function TOcvRect.New(AX, AY, AWidth, AHeight: Integer): TOcvRect;
begin
  Result.X := AX;
  Result.Y := AY;
  Result.Width := AWidth;
  Result.Height := AHeight;
end;

function TOcvRect.Right: Integer;
begin
  Result := X + Width;
end;

function TOcvRect.Bottom: Integer;
begin
  Result := Y + Height;
end;

function TOcvRect.Area: Integer;
begin
  Result := Width * Height;
end;

function TOcvRect.IsEmpty: Boolean;
begin
  Result := (Width <= 0) or (Height <= 0);
end;

function TOcvRect.Center: TOcvPoint;
begin
  Result.X := X + Width div 2;
  Result.Y := Y + Height div 2;
end;

class function TOcvScalar.New(AV0, AV1, AV2, AV3: Double): TOcvScalar;
begin
  Result.V0 := AV0;
  Result.V1 := AV1;
  Result.V2 := AV2;
  Result.V3 := AV3;
end;

class function TOcvScalar.NewBGR(AB, AG, AR, AA: Double): TOcvScalar;
begin
  Result.V0 := AB;
  Result.V1 := AG;
  Result.V2 := AR;
  Result.V3 := AA;
end;

class function TOcvScalar.NewGray(AV: Double): TOcvScalar;
begin
  Result.V0 := AV;
  Result.V1 := 0;
  Result.V2 := 0;
  Result.V3 := 0;
end;

class function TOcvRotatedRect.New(const ACenter: TOcvPoint2f; const ASize: TOcvSize2f;
  AAngle: Single): TOcvRotatedRect;
begin
  Result.Center := ACenter;
  Result.Size := ASize;
  Result.Angle := AAngle;
end;

class function TOcvTermCriteria.New(AType, AMaxCount: Integer;
  AEpsilon: Double): TOcvTermCriteria;
begin
  Result.&Type := AType;
  Result.MaxCount := AMaxCount;
  Result.Epsilon := AEpsilon;
end;

end.
