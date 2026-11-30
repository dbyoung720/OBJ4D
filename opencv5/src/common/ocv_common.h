//==============================================================================
//  cv4d - OpenCV 5 for Delphi  (纯虚接口 / pure virtual interface wrapper)
//------------------------------------------------------------------------------
//  文件: ocv_common.h
//  说明: 公共定义（通用类、结构体、异常处理、Mat 包裹类 OcvMat）。
//        本文件被所有模块的 .cpp 包含，属于 "common 公共单元" 的 C++ 侧。
//  约定:
//    1. 每个类只暴露 virtual __cdecl 方法，Delphi 端用 abstract 类一一对应;
//    2. 类中没有虚析构函数（虚析构会破坏 vtable 槽位顺序），
//       对象由 DestroySelf() / DestroyXxx() 释放;
//    3. 所有导出函数都是 extern "C" __cdecl，参数只使用 POD / 指针 / int 之类;
//    4. 所有导出函数与可能抛异常的虚方法内部都捕获异常，
//       错误信息由 cv4d_GetLastError() 取回（绝不让 C++ 异常穿越 DLL 边界）。
//==============================================================================
#ifndef CV4D_OCV_COMMON_H
#define CV4D_OCV_COMMON_H

#include <opencv2/core.hpp>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>
#include <exception>

#ifdef _MSC_VER
#  pragma warning(disable: 4251 4265 4275 4996)
#endif

#define CV4D_API extern "C" __declspec(dllexport)

//------------------------------------------------------------------------------
// 异常处理宏
//------------------------------------------------------------------------------
namespace cv4d {
    void SetError(const char* msg) noexcept;
}

#define CV4D_TRY      try {
#define CV4D_CATCH    }                                                              \
                      catch (const cv::Exception& e)  { cv4d::SetError(e.what()); }   \
                      catch (const std::exception& e) { cv4d::SetError(e.what()); }   \
                      catch (...)                     { cv4d::SetError("cv4d: unknown C++ exception"); }

//------------------------------------------------------------------------------
// 临时字符串
//   某些虚方法需要返回 const char*（例如取层名、取默认名）。
//   为避免调用方释放内存，这里用 8 槽环形缓冲：连续取 8 个以内都安全，
//   Delphi 侧应立即复制成 string。
//------------------------------------------------------------------------------
namespace cv4d {
    const char* TmpStr(const std::string& s) noexcept;
    const char* TmpStr(const char* s) noexcept;
}

//------------------------------------------------------------------------------
// 基础类型（与 Delphi cvtype.pas 中的 record 严格一致）
//------------------------------------------------------------------------------
#pragma pack(push, 8)

struct OcvPoint       { int    x, y; };                                  // cv::Point
struct OcvPoint2f     { float  x, y; };                                  // cv::Point2f
struct OcvPoint2d     { double x, y; };                                  // cv::Point2d
struct OcvPoint3f     { float  x, y, z; };                               // cv::Point3f
struct OcvPoint3d     { double x, y, z; };                               // cv::Point3d

struct OcvSize        { int    width, height; };                         // cv::Size
struct OcvSize2f      { float  width, height; };                         // cv::Size2f
struct OcvSize2d      { double width, height; };                         // cv::Size2d

struct OcvRect        { int    x, y, width, height; };                   // cv::Rect
struct OcvRect2f      { float  x, y, width, height; };                   // cv::Rect2f
struct OcvRect2d      { double x, y, width, height; };                   // cv::Rect2d

struct OcvScalar      { double v0, v1, v2, v3; };                        // cv::Scalar
struct OcvVec3d       { double v0, v1, v2; };
struct OcvVec3f       { float  v0, v1, v2; };
struct OcvVec4i       { int    v0, v1, v2, v3; };

struct OcvRotatedRect { OcvPoint2f center; OcvSize2f size; float angle; };
struct OcvTermCriteria{ int type; int maxCount; double epsilon; };

struct OcvKeyPoint    // cv::KeyPoint
{
    float ptX, ptY;
    float size;
    float angle;
    float response;
    int   octave;
    int   class_id;
};

struct OcvDMatch      // cv::DMatch
{
    int   queryIdx;
    int   trainIdx;
    int   imgIdx;
    float distance;
};

// cv::line_descriptor::KeyLine —— 线段特征（LSD / BinaryDescriptor）
// 字段顺序与 OpenCV 完全一致，可直接 memcpy；cvtype.pas 里 TOcvKeyLine 必须同布局。
struct OcvKeyLine
{
    float angle;                  // 线段方向
    int   class_id;               // 所属直线编号
    int   octave;                 // 金字塔层
    float ptX, ptY;               // 中点
    float response;               // 响应强度
    float size;                   // 最小包围区域
    float startPointX, startPointY;   // 原图中的起点
    float endPointX,   endPointY;     // 原图中的终点
    float sPointInOctaveX, sPointInOctaveY;   // 本层中的起点
    float ePointInOctaveX, ePointInOctaveY;   // 本层中的终点
    float lineLength;             // 线段长度
    int   numOfPixels;            // 覆盖像素数
};

struct OcvMoments     // cv::Moments
{
    double m00, m10, m01, m20, m11, m02, m30, m21, m12, m03;
    double mu20, mu11, mu02, mu30, mu21, mu12, mu03;
    double nu20, nu11, nu02, nu30, nu21, nu12, nu03;
};

#pragma pack(pop)

//------------------------------------------------------------------------------
// POD <-> cv 类型转换
//------------------------------------------------------------------------------
namespace cv4d {

    inline cv::Point        To(const OcvPoint& p)    { return cv::Point(p.x, p.y); }
    inline cv::Size         To(const OcvSize& s)     { return cv::Size(s.width, s.height); }
    inline cv::Rect         To(const OcvRect& r)     { return cv::Rect(r.x, r.y, r.width, r.height); }
    inline cv::Scalar       To(const OcvScalar& s)   { return cv::Scalar(s.v0, s.v1, s.v2, s.v3); }
    inline cv::Point2f      To(const OcvPoint2f& p)  { return cv::Point2f(p.x, p.y); }
    inline cv::Point2d      To(const OcvPoint2d& p)  { return cv::Point2d(p.x, p.y); }
    inline cv::Size2f       To(const OcvSize2f& s)   { return cv::Size2f(s.width, s.height); }
    inline cv::RotatedRect  To(const OcvRotatedRect& r)  { return cv::RotatedRect(To(r.center), To(r.size), r.angle); }
    inline cv::TermCriteria To(const OcvTermCriteria& t) { return cv::TermCriteria(t.type, t.maxCount, t.epsilon); }

    inline OcvPoint        From(const cv::Point& p)     { OcvPoint r; r.x = p.x; r.y = p.y; return r; }
    inline OcvPoint2f      From(const cv::Point2f& p)   { OcvPoint2f r; r.x = p.x; r.y = p.y; return r; }
    inline OcvPoint2d      From(const cv::Point2d& p)   { OcvPoint2d r; r.x = p.x; r.y = p.y; return r; }
    inline OcvSize         From(const cv::Size& s)      { OcvSize r; r.width = s.width; r.height = s.height; return r; }
    inline OcvRect         From(const cv::Rect& r)      { OcvRect o; o.x = r.x; o.y = r.y; o.width = r.width; o.height = r.height; return o; }
    inline OcvScalar       From(const cv::Scalar& s)    { OcvScalar o; o.v0 = s[0]; o.v1 = s[1]; o.v2 = s[2]; o.v3 = s[3]; return o; }
    inline OcvRotatedRect  From(const cv::RotatedRect& r)
                           { OcvRotatedRect o; o.center = From(r.center);
                             o.size.width = r.size.width; o.size.height = r.size.height; o.angle = r.angle; return o; }
    inline OcvKeyPoint     From(const cv::KeyPoint& k)
                           { OcvKeyPoint o; o.ptX = k.pt.x; o.ptY = k.pt.y; o.size = k.size; o.angle = k.angle;
                             o.response = k.response; o.octave = k.octave; o.class_id = k.class_id; return o; }
    inline cv::KeyPoint    To(const OcvKeyPoint& k)
                           { cv::KeyPoint o; o.pt = cv::Point2f(k.ptX, k.ptY); o.size = k.size; o.angle = k.angle;
                             o.response = k.response; o.octave = k.octave; o.class_id = k.class_id; return o; }
    inline OcvDMatch       From(const cv::DMatch& d)
                           { OcvDMatch o; o.queryIdx = d.queryIdx; o.trainIdx = d.trainIdx; o.imgIdx = d.imgIdx; o.distance = d.distance; return o; }
    inline OcvMoments      From(const cv::Moments& m)
                           { OcvMoments o; std::memcpy(&o, &m, sizeof(o)); return o; }

    static_assert(sizeof(OcvPoint)    == sizeof(cv::Point),    "OcvPoint layout");
    static_assert(sizeof(OcvRect)     == sizeof(cv::Rect),     "OcvRect layout");
    static_assert(sizeof(OcvScalar)   == sizeof(cv::Scalar),   "OcvScalar layout");
    static_assert(sizeof(OcvKeyPoint) == sizeof(cv::KeyPoint), "OcvKeyPoint layout");
    static_assert(sizeof(OcvDMatch)   == sizeof(cv::DMatch),   "OcvDMatch layout");
    static_assert(sizeof(OcvMoments)  == sizeof(cv::Moments),  "OcvMoments layout");
}


//------------------------------------------------------------------------------
// 元素读写（带完整边界检查 + 自动深度转换）
//   Delphi 侧 GetF32/GetU8/GetI32 等都可作用于任意深度的 Mat，
//   越界或空 Mat 一律返回 0 / 忽略写入，绝不崩溃。
//------------------------------------------------------------------------------
namespace cv4d {

    inline bool ValidIndex(const cv::Mat& m, int r, int c, int cn)
    {
        return !m.empty() && r >= 0 && r < m.rows && c >= 0 && c < m.cols && cn >= 0 && cn < m.channels();
    }

    inline double ReadElem(const cv::Mat& m, int r, int c, int cn)
    {
        if (!ValidIndex(m, r, c, cn)) return 0.0;
        const int idx = c * m.channels() + cn;
        const unsigned char* row = m.ptr(r);
        switch (m.depth())
        {
            case CV_8U:  return (double)reinterpret_cast<const unsigned char*>(row)[idx];
            case CV_8S:  return (double)reinterpret_cast<const signed char*>(row)[idx];
            case CV_16U: return (double)reinterpret_cast<const unsigned short*>(row)[idx];
            case CV_16S: return (double)reinterpret_cast<const short*>(row)[idx];
            case CV_32S: return (double)reinterpret_cast<const int*>(row)[idx];
            case CV_32F: return (double)reinterpret_cast<const float*>(row)[idx];
            case CV_64F: return reinterpret_cast<const double*>(row)[idx];
            default:     return 0.0;
        }
    }

    inline void WriteElem(cv::Mat& m, int r, int c, int cn, double v)
    {
        if (!ValidIndex(m, r, c, cn)) return;
        const int idx = c * m.channels() + cn;
        unsigned char* row = m.ptr(r);
        switch (m.depth())
        {
            case CV_8U:
                reinterpret_cast<unsigned char*>(row)[idx] = (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : v + 0.5));
                break;
            case CV_8S:
                reinterpret_cast<signed char*>(row)[idx] = (signed char)(v < -128 ? -128 : (v > 127 ? 127 : v + (v < 0 ? -0.5 : 0.5)));
                break;
            case CV_16U: reinterpret_cast<unsigned short*>(row)[idx] = (unsigned short)v; break;
            case CV_16S: reinterpret_cast<short*>(row)[idx] = (short)v; break;
            case CV_32S: reinterpret_cast<int*>(row)[idx] = (int)(v < 0 ? v - 0.5 : v + 0.5); break;
            case CV_32F: reinterpret_cast<float*>(row)[idx] = (float)v; break;
            case CV_64F: reinterpret_cast<double*>(row)[idx] = v; break;
            default: break;
        }
    }

} // namespace cv4d

//------------------------------------------------------------------------------
// OcvMat : cv::Mat 的纯虚接口包裹类
//   Delphi 端 OcvMat 类的虚方法顺序必须与下面完全一致！
//------------------------------------------------------------------------------
class OcvMat
{
public:
    OcvMat(int rows, int cols, int type) : mat(rows, cols, type) {}
    OcvMat() : mat() {}
    explicit OcvMat(const cv::Mat& m) : mat(m) {}

    // ---- 基本信息（不会抛异常） ----
    virtual int    __cdecl GetWidth()       { return mat.cols; }
    virtual int    __cdecl GetHeight()      { return mat.rows; }
    virtual int    __cdecl GetChannels()    { return mat.channels(); }
    virtual int    __cdecl GetDepth()       { return mat.depth(); }
    virtual bool   __cdecl IsEmpty()        { return mat.empty(); }
    virtual unsigned char* __cdecl GetData(){ return mat.data; }
    virtual size_t __cdecl GetTotalBytes()  { return mat.empty() ? 0 : mat.total() * mat.elemSize(); }
    virtual void   __cdecl Release()        { mat.release(); }

    virtual int    __cdecl GetType()        { return mat.type(); }
    virtual int    __cdecl GetDims()        { return mat.dims; }
    virtual int    __cdecl GetElemSize()    { return (int)mat.elemSize(); }
    virtual int    __cdecl GetElemSize1()   { return (int)mat.elemSize1(); }
    virtual size_t __cdecl GetStep()        { return mat.empty() ? 0 : (size_t)mat.step[0]; }
    virtual size_t __cdecl GetStep1()       { return mat.empty() ? 0 : mat.step1(); }
    virtual size_t __cdecl GetTotal()       { return mat.total(); }
    virtual bool   __cdecl IsContinuous()   { return mat.isContinuous(); }
    virtual bool   __cdecl IsSubmatrix()    { return mat.isSubmatrix(); }
    virtual unsigned char* __cdecl GetRowData(int row)
                        { return (mat.empty() || row < 0 || row >= mat.rows) ? nullptr : mat.ptr(row); }

    // ---- 创建 / 赋值 ----
    virtual void   __cdecl Create(int rows, int cols, int type)
                        { CV4D_TRY mat.create(rows, cols, type); CV4D_CATCH }
    virtual void   __cdecl CreateZeros(int rows, int cols, int type)
                        { CV4D_TRY mat = cv::Mat::zeros(rows, cols, type); CV4D_CATCH }
    virtual void   __cdecl CreateOnes(int rows, int cols, int type)
                        { CV4D_TRY mat = cv::Mat::ones(rows, cols, type); CV4D_CATCH }
    virtual void   __cdecl CreateEye(int rows, int cols, int type)
                        { CV4D_TRY mat = cv::Mat::eye(rows, cols, type); CV4D_CATCH }
    virtual void   __cdecl CloneTo(OcvMat* dst)
                        { CV4D_TRY dst->mat = mat.clone(); CV4D_CATCH }
    virtual void   __cdecl CopyTo(OcvMat* dst)
                        { CV4D_TRY mat.copyTo(dst->mat); CV4D_CATCH }
    virtual void   __cdecl CopyToMask(OcvMat* dst, OcvMat* mask)
                        { CV4D_TRY mat.copyTo(dst->mat, mask ? mask->mat : cv::noArray()); CV4D_CATCH }
    virtual void   __cdecl Assign(OcvMat* src)
                        { CV4D_TRY mat = src->mat; CV4D_CATCH }
    virtual void   __cdecl ConvertTo(OcvMat* dst, int rtype, double alpha, double beta)
                        { CV4D_TRY mat.convertTo(dst->mat, rtype, alpha, beta); CV4D_CATCH }
    virtual void   __cdecl SetTo(double v0, double v1, double v2, double v3, OcvMat* mask)
                        { CV4D_TRY mat.setTo(cv::Scalar(v0, v1, v2, v3), mask ? mask->mat : cv::noArray()); CV4D_CATCH }
    virtual void   __cdecl SetIdentity(double v0)
                        { CV4D_TRY cv::setIdentity(mat, cv::Scalar(v0)); CV4D_CATCH }

    // ---- 区域 / 形状 ----
    virtual void   __cdecl RowTo(int row, OcvMat* dst)
                        { CV4D_TRY dst->mat = mat.row(row); CV4D_CATCH }
    virtual void   __cdecl ColTo(int col, OcvMat* dst)
                        { CV4D_TRY dst->mat = mat.col(col); CV4D_CATCH }
    virtual void   __cdecl RowRangeTo(int s, int e, OcvMat* dst)
                        { CV4D_TRY dst->mat = mat.rowRange(s, e); CV4D_CATCH }
    virtual void   __cdecl ColRangeTo(int s, int e, OcvMat* dst)
                        { CV4D_TRY dst->mat = mat.colRange(s, e); CV4D_CATCH }
    virtual void   __cdecl RoiTo(int x, int y, int w, int h, OcvMat* dst)
                        { CV4D_TRY dst->mat = mat(cv::Rect(x, y, w, h)); CV4D_CATCH }
    virtual void   __cdecl AdjustROI(int top, int bottom, int left, int right)
                        { CV4D_TRY mat.adjustROI(top, bottom, left, right); CV4D_CATCH }
    virtual void   __cdecl ReshapeTo(int cn, int rows, OcvMat* dst)
                        { CV4D_TRY dst->mat = mat.reshape(cn, rows); CV4D_CATCH }
    virtual void   __cdecl DiagTo(int d, OcvMat* dst)
                        { CV4D_TRY dst->mat = mat.diag(d); CV4D_CATCH }
    virtual void   __cdecl TransposeTo(OcvMat* dst)
                        { CV4D_TRY cv::transpose(mat, dst->mat); CV4D_CATCH }

    // ---- 元素访问（按深度区分；越界时返回 0 / 忽略写入） ----
    virtual unsigned char __cdecl GetU8(int row, int col, int cn)
                        { CV4D_TRY return (unsigned char)cv4d::ReadElem(mat, row, col, cn); CV4D_CATCH return 0; }
    virtual void   __cdecl SetU8(int row, int col, int cn, unsigned char v)
                        { CV4D_TRY cv4d::WriteElem(mat, row, col, cn, (double)v); CV4D_CATCH }
    virtual float  __cdecl GetF32(int row, int col, int cn)
                        { CV4D_TRY return (float)cv4d::ReadElem(mat, row, col, cn); CV4D_CATCH return 0; }
    virtual void   __cdecl SetF32(int row, int col, int cn, float v)
                        { CV4D_TRY cv4d::WriteElem(mat, row, col, cn, (double)v); CV4D_CATCH }
    virtual double __cdecl GetF64(int row, int col, int cn)
                        { CV4D_TRY return cv4d::ReadElem(mat, row, col, cn); CV4D_CATCH return 0; }
    virtual void   __cdecl SetF64(int row, int col, int cn, double v)
                        { CV4D_TRY cv4d::WriteElem(mat, row, col, cn, v); CV4D_CATCH }
    virtual int    __cdecl GetI32(int row, int col, int cn)
                        { CV4D_TRY return (int)cv4d::ReadElem(mat, row, col, cn); CV4D_CATCH return 0; }
    virtual void   __cdecl SetI32(int row, int col, int cn, int v)
                        { CV4D_TRY cv4d::WriteElem(mat, row, col, cn, (double)v); CV4D_CATCH }

    // ---- N 维形状查询（dnn blob 等 dims>2 的场景用这个，不要用 GetWidth/GetHeight） ----
    virtual int    __cdecl GetDimSize(int dim)
                        { return (dim >= 0 && dim < static_cast<int>(mat.size.p ? mat.dims : 0)) ? mat.size[dim] : -1; }

    // ---- 原生访问（仅供 DLL 内部各模块使用） ----
    cv::Mat&       Native()       { return mat; }
    const cv::Mat& Native() const { return mat; }

    void __cdecl DestroySelf() { delete this; }

private:
    cv::Mat mat;
};

namespace cv4d {
    inline cv::Mat&       M(OcvMat* p)       { return p->Native(); }
    inline const cv::Mat& M(const OcvMat* p) { return p->Native(); }
    inline OcvMat*        Wrap(const cv::Mat& m) { return new OcvMat(m); }
}

//------------------------------------------------------------------------------
// 容器类（std::vector 的包裹）
//   vtable 布局（Delphi 必须一致）:
//     0 GetCount   1 GetData   2 Clear   3 Reserve   4 Resize   5 AddPtr
//   派生类再追加自己的 Add 等方法（槽位 6 起）。
//------------------------------------------------------------------------------
template <typename T>
class OcvVectorBase
{
public:
    virtual int  __cdecl GetCount() { return static_cast<int>(v.size()); }
    virtual T*   __cdecl GetData()  { return v.empty() ? nullptr : v.data(); }
    virtual void __cdecl Clear()    { v.clear(); }
    virtual void __cdecl Reserve(int n) { if (n > 0) v.reserve(static_cast<size_t>(n)); }
    virtual void __cdecl Resize(int n)  { v.resize(n > 0 ? static_cast<size_t>(n) : 0); }
    virtual void __cdecl AddPtr(const T* src, int count) { if (src && count > 0) v.insert(v.end(), src, src + count); }

    void __cdecl DestroySelf() { delete this; }

    std::vector<T> v;
};

class OcvIntVector : public OcvVectorBase<int>
{
public:
    virtual void __cdecl Add(int value) { v.push_back(value); }
    // 越界返回 0（槽位 7）
    virtual int  __cdecl GetAtValue(int index) { return (index < 0 || index >= (int)v.size()) ? 0 : v[index]; }
};

class OcvFloatVector : public OcvVectorBase<float>
{
public:
    virtual void   __cdecl Add(float value) { v.push_back(value); }
    virtual double __cdecl GetAtValue(int index) { return (index < 0 || index >= (int)v.size()) ? 0.0 : (double)v[index]; }
};

class OcvDoubleVector : public OcvVectorBase<double>
{
public:
    virtual void __cdecl Add(double value) { v.push_back(value); }
};

class OcvByteVector : public OcvVectorBase<unsigned char>
{
public:
    virtual void __cdecl Add(unsigned char value) { v.push_back(value); }
};

class OcvPointVector : public OcvVectorBase<OcvPoint>
{
public:
    virtual void __cdecl Add(int x, int y) { OcvPoint p; p.x = x; p.y = y; v.push_back(p); }
};

class OcvPoint2fVector : public OcvVectorBase<OcvPoint2f>
{
public:
    virtual void __cdecl Add(float x, float y) { OcvPoint2f p; p.x = x; p.y = y; v.push_back(p); }
};

class OcvRectVector : public OcvVectorBase<OcvRect>
{
public:
    virtual void __cdecl Add(int x, int y, int w, int h) { OcvRect r; r.x = x; r.y = y; r.width = w; r.height = h; v.push_back(r); }
};

class OcvKeyPointVector : public OcvVectorBase<OcvKeyPoint>
{
public:
    virtual void __cdecl AddEx(float x, float y, float size, float angle, float response, int octave, int classId)
    {
        OcvKeyPoint k; k.ptX = x; k.ptY = y; k.size = size; k.angle = angle;
        k.response = response; k.octave = octave; k.class_id = classId;
        v.push_back(k);
    }
};

class OcvDMatchVector : public OcvVectorBase<OcvDMatch>
{
public:
    virtual void __cdecl AddEx(int queryIdx, int trainIdx, int imgIdx, float distance)
    {
        OcvDMatch d; d.queryIdx = queryIdx; d.trainIdx = trainIdx; d.imgIdx = imgIdx; d.distance = distance;
        v.push_back(d);
    }
};

class OcvMatVector : public OcvVectorBase<OcvMat*>   // 内部持有 OcvMat 对象
{
public:
    // 注意：这里必须**新建**一个 OcvMat 存进去。DestroySelf() 会 delete 容器里的每个
    // 元素，如果直接 push 调用方传进来的指针，容器销毁时会把调用方的 Mat 一起删掉
    // （调用方再访问就是野指针）。所以 AddMat 语义是"复制一份进来"。
    virtual void __cdecl AddMat(OcvMat* m)
    {
        if (!m) return;
        CV4D_TRY v.push_back(new OcvMat(m->Native())); CV4D_CATCH
    }
    // 把第 index 个 Mat 的头部（共享数据）赋值给 dst
    virtual void __cdecl GetAt(int index, OcvMat* dst)
    {
        if (index < 0 || index >= (int)v.size() || v[index] == nullptr)
        {
            CV4D_TRY dst->Native().release(); CV4D_CATCH
            return;
        }
        CV4D_TRY dst->Native() = v[index]->Native(); CV4D_CATCH
    }
    void __cdecl DestroySelf()
    {
        for (size_t i = 0; i < v.size(); ++i) delete v[i];
        v.clear();
        delete this;
    }
};

//------------------------------------------------------------------------------
// 字符串容器：std::vector<std::string>
//   vtable: 0..5 同 OcvVectorBase, 6 AddStr, 7 GetAt
//------------------------------------------------------------------------------
class OcvStringVector : public OcvVectorBase<std::string>
{
public:
    virtual void __cdecl AddStr(const char* s) { v.push_back(std::string(s ? s : "")); }

    // 返回内部指针（不复制），生命周期 = 容器不被修改期间
    virtual const char* __cdecl GetAt(int index)
    {
        if (index < 0 || index >= (int)v.size()) return "";
        return v[index].c_str();
    }
};

//------------------------------------------------------------------------------
// 轮廓容器：std::vector<std::vector<cv::Point>>
//   vtable: 0 GetCount 1 GetPointCount 2 GetPoints 3 Clear 4 Resize
//           5 Add 6 AddPoint 7 ReservePoints
//------------------------------------------------------------------------------
class OcvContours
{
public:
    virtual int  __cdecl GetCount()
                 { return static_cast<int>(c.size()); }
    virtual int  __cdecl GetPointCount(int index)
                 { return (index < 0 || index >= (int)c.size()) ? 0 : static_cast<int>(c[index].size()); }
    virtual OcvPoint* __cdecl GetPoints(int index)
                 { return (index < 0 || index >= (int)c.size() || c[index].empty())
                          ? nullptr : reinterpret_cast<OcvPoint*>(c[index].data()); }
    virtual void __cdecl Clear() { c.clear(); }
    virtual void __cdecl Resize(int n) { c.resize(n > 0 ? static_cast<size_t>(n) : 0); }
    virtual void __cdecl Add() { c.push_back(std::vector<cv::Point>()); }
    virtual void __cdecl AddPoint(int contourIndex, int x, int y)
                 {
                     if (contourIndex < 0 || contourIndex >= (int)c.size()) return;
                     c[contourIndex].push_back(cv::Point(x, y));
                 }
    virtual void __cdecl ReservePoints(int contourIndex, int n)
                 {
                     if (contourIndex < 0 || contourIndex >= (int)c.size() || n <= 0) return;
                     c[contourIndex].reserve(static_cast<size_t>(n));
                 }

    void __cdecl DestroySelf() { delete this; }

    std::vector<std::vector<cv::Point> > c;
};

//------------------------------------------------------------------------------
// Mat 二维表容器：std::vector<std::vector<cv::Mat>>
//   用于 structured_light 这类"多组图案序列"的接口
//   （例如 decode 的 patternImages 是 vector<vector<Mat>>）。
//   vtable: 0 GetRows 1 GetRowCount 2 AddRow 3 AddMat 4 GetMat 5 Clear
//------------------------------------------------------------------------------
class OcvMatGrid
{
public:
    virtual int __cdecl GetRows() { return static_cast<int>(g.size()); }

    virtual int __cdecl GetRowCount(int row) { return (row < 0 || row >= (int)g.size()) ? 0 : static_cast<int>(g[row].size()); }

    /// 追加一个空行
    virtual void __cdecl AddRow() { g.push_back(std::vector<cv::Mat>()); }

    /// 把 mat 追加到第 row 行的末尾（row 越界时忽略）
    virtual void __cdecl AddMat(int row, OcvMat* mat)
    {
        if (!mat || row < 0 || row >= (int)g.size()) return;
        CV4D_TRY g[row].push_back(mat->Native()); CV4D_CATCH
    }

    /// 取第 row 行第 index 个 Mat 到 dst
    virtual void __cdecl GetMat(int row, int index, OcvMat* dst)
    {
        if (!dst || row < 0 || row >= (int)g.size()) return;
        if (index < 0 || index >= (int)g[row].size()) return;
        CV4D_TRY dst->Native() = g[row][index]; CV4D_CATCH
    }

    virtual void __cdecl Clear() { g.clear(); }

    void __cdecl DestroySelf() { delete this; }

    std::vector<std::vector<cv::Mat> > g;
};

#endif // CV4D_OCV_COMMON_H
