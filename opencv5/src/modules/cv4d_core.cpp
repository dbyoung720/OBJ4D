//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_core.cpp   (模块: core 核心模块)
//  内容: Mat 的创建/销毁、矩阵运算、逐元素算术、统计、位运算等
//==============================================================================
#include "../common/ocv_common.h"

using namespace cv4d;

//------------------------------------------------------------------------------
// OcvMat 生命周期
//------------------------------------------------------------------------------
CV4D_API OcvMat* __cdecl CreateOcvMat(int rows, int cols, int type)
{
    CV4D_TRY
        return new OcvMat(rows, cols, type);
    CV4D_CATCH
    return nullptr;
}

// 由外部内存创建 Mat（不拷贝数据，外部缓冲必须比 Mat 生命周期长）
CV4D_API OcvMat* __cdecl CreateOcvMatFromData(int rows, int cols, int type,
                                              unsigned char* data, size_t step)
{
    CV4D_TRY
        cv::Mat m(rows, cols, type, data, step);
        return new OcvMat(m);
    CV4D_CATCH
    return nullptr;
}

// 由字节数组创建 Mat（深拷贝）
CV4D_API OcvMat* __cdecl CreateOcvMatFromBytes(int rows, int cols, int type,
                                               const unsigned char* data, size_t size)
{
    CV4D_TRY
        cv::Mat m(rows, cols, type);
        if (data && size >= m.total() * m.elemSize())
            std::memcpy(m.data, data, m.total() * m.elemSize());
        return new OcvMat(m);
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvMat(OcvMat* p)
{
    if (p) p->DestroySelf();
}

//==============================================================================
//  OcvCore : core 模块的纯函数集合
//    Delphi 端 OcvCore 类的方法顺序必须与下面完全一致！
//    无内部状态，DLL 内为进程级单例，DestroyOcvCore 不真正释放。
//==============================================================================
class OcvCore
{
public:
    virtual void __cdecl Add(OcvMat* a, OcvMat* b, OcvMat* dst, OcvMat* mask, int dtype)
{
    if (!a || !b || !dst) return;
    CV4D_TRY
        cv::add(M(a), M(b), M(dst), mask ? M(mask) : cv::noArray(), dtype);
    CV4D_CATCH
}

    virtual void __cdecl AddScalar(OcvMat* a, double v0, double v1, double v2, double v3,
                                     OcvMat* dst, OcvMat* mask, int dtype)
{
    if (!a || !dst) return;
    CV4D_TRY
        cv::add(M(a), cv::Scalar(v0, v1, v2, v3), M(dst), mask ? M(mask) : cv::noArray(), dtype);
    CV4D_CATCH
}

    virtual void __cdecl Subtract(OcvMat* a, OcvMat* b, OcvMat* dst, OcvMat* mask, int dtype)
{
    if (!a || !b || !dst) return;
    CV4D_TRY
        cv::subtract(M(a), M(b), M(dst), mask ? M(mask) : cv::noArray(), dtype);
    CV4D_CATCH
}

    virtual void __cdecl SubtractScalar(OcvMat* a, double v0, double v1, double v2, double v3,
                                          OcvMat* dst, OcvMat* mask, int dtype)
{
    if (!a || !dst) return;
    CV4D_TRY
        cv::subtract(M(a), cv::Scalar(v0, v1, v2, v3), M(dst), mask ? M(mask) : cv::noArray(), dtype);
    CV4D_CATCH
}

    virtual void __cdecl Multiply(OcvMat* a, OcvMat* b, OcvMat* dst, double scale, int dtype)
{
    if (!a || !b || !dst) return;
    CV4D_TRY
        cv::multiply(M(a), M(b), M(dst), scale, dtype);
    CV4D_CATCH
}

    virtual void __cdecl Divide(OcvMat* a, OcvMat* b, OcvMat* dst, double scale, int dtype)
{
    if (!a || !b || !dst) return;
    CV4D_TRY
        cv::divide(M(a), M(b), M(dst), scale, dtype);
    CV4D_CATCH
}

    virtual void __cdecl DivideScalar(double v, OcvMat* a, OcvMat* dst, int dtype)
{
    if (!a || !dst) return;
    CV4D_TRY
        cv::divide(v, M(a), M(dst), dtype);
    CV4D_CATCH
}

    virtual void __cdecl Absdiff(OcvMat* a, OcvMat* b, OcvMat* dst)
{
    if (!a || !b || !dst) return;
    CV4D_TRY
        cv::absdiff(M(a), M(b), M(dst));
    CV4D_CATCH
}

    virtual void __cdecl AbsdiffScalar(OcvMat* a, double v0, double v1, double v2, double v3, OcvMat* dst)
{
    if (!a || !dst) return;
    CV4D_TRY
        cv::absdiff(M(a), cv::Scalar(v0, v1, v2, v3), M(dst));
    CV4D_CATCH
}

    virtual void __cdecl AddWeighted(OcvMat* a, double alpha, OcvMat* b, double beta,
                                       double gamma, OcvMat* dst, int dtype)
{
    if (!a || !b || !dst) return;
    CV4D_TRY
        cv::addWeighted(M(a), alpha, M(b), beta, gamma, M(dst), dtype);
    CV4D_CATCH
}

    virtual void __cdecl ScaleAdd(OcvMat* a, double alpha, OcvMat* b, OcvMat* dst)
{
    if (!a || !b || !dst) return;
    CV4D_TRY
        cv::scaleAdd(M(a), alpha, M(b), M(dst));
    CV4D_CATCH
}

    virtual void __cdecl Sqrt(OcvMat* src, OcvMat* dst)
{
    if (!src || !dst) return;
    CV4D_TRY cv::sqrt(M(src), M(dst)); CV4D_CATCH
}

    virtual void __cdecl Pow(OcvMat* src, double power, OcvMat* dst)
{
    if (!src || !dst) return;
    CV4D_TRY cv::pow(M(src), power, M(dst)); CV4D_CATCH
}

    virtual void __cdecl Exp(OcvMat* src, OcvMat* dst)
{
    if (!src || !dst) return;
    CV4D_TRY cv::exp(M(src), M(dst)); CV4D_CATCH
}

    virtual void __cdecl Log(OcvMat* src, OcvMat* dst)
{
    if (!src || !dst) return;
    CV4D_TRY cv::log(M(src), M(dst)); CV4D_CATCH
}

    virtual void __cdecl ConvertScaleAbs(OcvMat* src, OcvMat* dst, double alpha, double beta)
{
    if (!src || !dst) return;
    CV4D_TRY cv::convertScaleAbs(M(src), M(dst), alpha, beta); CV4D_CATCH
}

    virtual void __cdecl Normalize(OcvMat* src, OcvMat* dst, double alpha, double beta,
                                     int normType, int dtype, OcvMat* mask)
{
    if (!src || !dst) return;
    CV4D_TRY
        cv::normalize(M(src), M(dst), alpha, beta, normType, dtype, mask ? M(mask) : cv::noArray());
    CV4D_CATCH
}

    //------------------------------------------------------------------------------
    // 位运算
    //------------------------------------------------------------------------------
    virtual void __cdecl BitwiseAnd(OcvMat* a, OcvMat* b, OcvMat* dst, OcvMat* mask)
{
    if (!a || !b || !dst) return;
    CV4D_TRY cv::bitwise_and(M(a), M(b), M(dst), mask ? M(mask) : cv::noArray()); CV4D_CATCH
}

    virtual void __cdecl BitwiseOr(OcvMat* a, OcvMat* b, OcvMat* dst, OcvMat* mask)
{
    if (!a || !b || !dst) return;
    CV4D_TRY cv::bitwise_or(M(a), M(b), M(dst), mask ? M(mask) : cv::noArray()); CV4D_CATCH
}

    virtual void __cdecl BitwiseXor(OcvMat* a, OcvMat* b, OcvMat* dst, OcvMat* mask)
{
    if (!a || !b || !dst) return;
    CV4D_TRY cv::bitwise_xor(M(a), M(b), M(dst), mask ? M(mask) : cv::noArray()); CV4D_CATCH
}

    virtual void __cdecl BitwiseNot(OcvMat* src, OcvMat* dst, OcvMat* mask)
{
    if (!src || !dst) return;
    CV4D_TRY cv::bitwise_not(M(src), M(dst), mask ? M(mask) : cv::noArray()); CV4D_CATCH
}

    //------------------------------------------------------------------------------
    // 比较 / 逻辑
    //------------------------------------------------------------------------------
    virtual void __cdecl Compare(OcvMat* a, OcvMat* b, OcvMat* dst, int cmpOp)
{
    if (!a || !b || !dst) return;
    CV4D_TRY cv::compare(M(a), M(b), M(dst), cmpOp); CV4D_CATCH
}

    virtual void __cdecl CompareScalar(OcvMat* a, double v0, double v1, double v2, double v3,
                                         OcvMat* dst, int cmpOp)
{
    if (!a || !dst) return;
    CV4D_TRY cv::compare(M(a), cv::Scalar(v0, v1, v2, v3), M(dst), cmpOp); CV4D_CATCH
}

    virtual void __cdecl InRange(OcvMat* src, double lo0, double lo1, double lo2, double lo3,
                                   double hi0, double hi1, double hi2, double hi3, OcvMat* dst)
{
    if (!src || !dst) return;
    CV4D_TRY
        cv::inRange(M(src), cv::Scalar(lo0, lo1, lo2, lo3), cv::Scalar(hi0, hi1, hi2, hi3), M(dst));
    CV4D_CATCH
}

    virtual void __cdecl Max(OcvMat* a, OcvMat* b, OcvMat* dst)
{
    if (!a || !b || !dst) return;
    CV4D_TRY cv::max(M(a), M(b), M(dst)); CV4D_CATCH
}

    virtual void __cdecl Min(OcvMat* a, OcvMat* b, OcvMat* dst)
{
    if (!a || !b || !dst) return;
    CV4D_TRY cv::min(M(a), M(b), M(dst)); CV4D_CATCH
}

    virtual void __cdecl LUT(OcvMat* src, OcvMat* lut, OcvMat* dst)
{
    if (!src || !lut || !dst) return;
    CV4D_TRY cv::LUT(M(src), M(lut), M(dst)); CV4D_CATCH
}

    //------------------------------------------------------------------------------
    // 统计
    //------------------------------------------------------------------------------
    virtual double __cdecl Sum(OcvMat* src, OcvScalar* out)
{
    if (!src) return 0;
    CV4D_TRY
        cv::Scalar s = cv::sum(M(src));
        if (out) *out = From(s);
        return s[0] + s[1] + s[2] + s[3];
    CV4D_CATCH
    return 0;
}

    virtual void __cdecl Mean(OcvMat* src, OcvMat* mask, OcvScalar* out)
{
    if (!src || !out) return;
    CV4D_TRY
        *out = From(cv::mean(M(src), mask ? M(mask) : cv::noArray()));
    CV4D_CATCH
}

    virtual void __cdecl MeanStdDev(OcvMat* src, OcvMat* mask, OcvScalar* meanOut, OcvScalar* stddevOut)
{
    if (!src) return;
    CV4D_TRY
        cv::Mat mv, sv;
        cv::meanStdDev(M(src), mv, sv, mask ? M(mask) : cv::noArray());
        if (meanOut)
        {
            meanOut->v0 = mv.total() > 0 ? mv.at<double>(0) : 0;
            meanOut->v1 = mv.total() > 1 ? mv.at<double>(1) : 0;
            meanOut->v2 = mv.total() > 2 ? mv.at<double>(2) : 0;
            meanOut->v3 = mv.total() > 3 ? mv.at<double>(3) : 0;
        }
        if (stddevOut)
        {
            stddevOut->v0 = sv.total() > 0 ? sv.at<double>(0) : 0;
            stddevOut->v1 = sv.total() > 1 ? sv.at<double>(1) : 0;
            stddevOut->v2 = sv.total() > 2 ? sv.at<double>(2) : 0;
            stddevOut->v3 = sv.total() > 3 ? sv.at<double>(3) : 0;
        }
    CV4D_CATCH
}

    virtual void __cdecl MinMaxLoc(OcvMat* src, OcvMat* mask,
                                    double* minVal, double* maxVal,
                                    OcvPoint* minLoc, OcvPoint* maxLoc)
{
    if (!src) return;
    CV4D_TRY
        double mn = 0, mx = 0;
        cv::Point mnLoc, mxLoc;
        // OpenCV 要求：多通道时不能同时求位置（除非无 mask）
        const bool withLoc = (M(src).channels() == 1) ||
                             (minLoc != nullptr || maxLoc != nullptr);
        const bool canLoc = (M(src).channels() == 1);
        cv::minMaxLoc(M(src), &mn, &mx,
                      canLoc ? &mnLoc : nullptr, canLoc ? &mxLoc : nullptr,
                      mask ? M(mask) : cv::noArray());
        (void)withLoc;
        if (minVal) *minVal = mn;
        if (maxVal) *maxVal = mx;
        if (minLoc) *minLoc = From(mnLoc);
        if (maxLoc) *maxLoc = From(mxLoc);
    CV4D_CATCH
}

    virtual int __cdecl CountNonZero(OcvMat* src)
{
    if (!src) return 0;
    CV4D_TRY return cv::countNonZero(M(src)); CV4D_CATCH
    return 0;
}

    virtual double __cdecl Norm(OcvMat* src, int normType, OcvMat* mask)
{
    if (!src) return 0;
    CV4D_TRY return cv::norm(M(src), normType, mask ? M(mask) : cv::noArray()); CV4D_CATCH
    return 0;
}

    virtual double __cdecl NormDiff(OcvMat* a, OcvMat* b, int normType, OcvMat* mask)
{
    if (!a || !b) return 0;
    CV4D_TRY return cv::norm(M(a), M(b), normType, mask ? M(mask) : cv::noArray()); CV4D_CATCH
    return 0;
}

    virtual int __cdecl FindNonZero(OcvMat* src, OcvPointVector* points)
{
    if (!src || !points) return 0;
    CV4D_TRY
        std::vector<cv::Point> v;
        cv::findNonZero(M(src), v);
        points->v.clear();
        points->v.reserve(v.size());
        for (size_t i = 0; i < v.size(); ++i) points->v.push_back(From(v[i]));
        return (int)v.size();
    CV4D_CATCH
    return 0;
}

    //------------------------------------------------------------------------------
    // 通道 / 拼接 / 变换
    //------------------------------------------------------------------------------
    virtual int __cdecl Split(OcvMat* src, OcvMatVector* mv)
{
    if (!src || !mv) return 0;
    CV4D_TRY
        std::vector<cv::Mat> planes;
        cv::split(M(src), planes);
        for (size_t i = 0; i < mv->v.size(); ++i) delete mv->v[i];
        mv->v.clear();
        for (size_t i = 0; i < planes.size(); ++i)
            mv->v.push_back(new OcvMat(planes[i]));
        return (int)planes.size();
    CV4D_CATCH
    return 0;
}

    virtual void __cdecl Merge(OcvMatVector* mv, OcvMat* dst)
{
    if (!mv || !dst) return;
    CV4D_TRY
        std::vector<cv::Mat> planes;
        for (size_t i = 0; i < mv->v.size(); ++i) planes.push_back(mv->v[i]->Native());
        cv::merge(planes, M(dst));
    CV4D_CATCH
}

    virtual void __cdecl HConcat(OcvMat* a, OcvMat* b, OcvMat* dst)
{
    if (!a || !b || !dst) return;
    CV4D_TRY cv::hconcat(M(a), M(b), M(dst)); CV4D_CATCH
}

    virtual void __cdecl VConcat(OcvMat* a, OcvMat* b, OcvMat* dst)
{
    if (!a || !b || !dst) return;
    CV4D_TRY cv::vconcat(M(a), M(b), M(dst)); CV4D_CATCH
}

    virtual void __cdecl Flip(OcvMat* src, OcvMat* dst, int flipCode)
{
    if (!src || !dst) return;
    CV4D_TRY cv::flip(M(src), M(dst), flipCode); CV4D_CATCH
}

    virtual void __cdecl Rotate(OcvMat* src, OcvMat* dst, int rotateCode)
{
    if (!src || !dst) return;
    CV4D_TRY cv::rotate(M(src), M(dst), rotateCode); CV4D_CATCH
}

    virtual void __cdecl RepeatMat(OcvMat* src, int ny, int nx, OcvMat* dst)
{
    if (!src || !dst) return;
    CV4D_TRY cv::repeat(M(src), ny, nx, M(dst)); CV4D_CATCH
}

    virtual void __cdecl Transpose(OcvMat* src, OcvMat* dst)
{
    if (!src || !dst) return;
    CV4D_TRY cv::transpose(M(src), M(dst)); CV4D_CATCH
}

    virtual void __cdecl Reduce(OcvMat* src, OcvMat* dst, int dim, int rtype, int dtype)
{
    if (!src || !dst) return;
    CV4D_TRY cv::reduce(M(src), M(dst), dim, rtype, dtype); CV4D_CATCH
}

    virtual void __cdecl Sort(OcvMat* src, OcvMat* dst, int flags)
{
    if (!src || !dst) return;
    CV4D_TRY cv::sort(M(src), M(dst), flags); CV4D_CATCH
}

    virtual void __cdecl SortIdx(OcvMat* src, OcvMat* dst, int flags)
{
    if (!src || !dst) return;
    CV4D_TRY cv::sortIdx(M(src), M(dst), flags); CV4D_CATCH
}

    //------------------------------------------------------------------------------
    // 线性代数
    //------------------------------------------------------------------------------
    virtual void __cdecl Mul(OcvMat* a, OcvMat* b, OcvMat* dst, double scale)
{
    if (!a || !b || !dst) return;
    CV4D_TRY cv::Mat r = M(a) * M(b) * scale; M(dst) = r; CV4D_CATCH
}

    virtual void __cdecl Gemm(OcvMat* a, OcvMat* b, double alpha, OcvMat* c, double beta,
                                OcvMat* dst, int flags)
{
    if (!a || !b || !dst) return;
    CV4D_TRY
        cv::gemm(M(a), M(b), alpha, c ? M(c) : cv::Mat(), beta, M(dst), flags);
    CV4D_CATCH
}

    virtual int __cdecl Invert(OcvMat* src, OcvMat* dst, int method)
{
    if (!src || !dst) return 0;
    CV4D_TRY return (int)cv::invert(M(src), M(dst), method); CV4D_CATCH
    return 0;
}

    virtual int __cdecl Solve(OcvMat* src1, OcvMat* src2, OcvMat* dst, int flags)
{
    if (!src1 || !src2 || !dst) return 0;
    CV4D_TRY return cv::solve(M(src1), M(src2), M(dst), flags) ? 1 : 0; CV4D_CATCH
    return 0;
}

    virtual double __cdecl Trace(OcvMat* src)
{
    if (!src) return 0;
    CV4D_TRY return cv::trace(M(src))[0]; CV4D_CATCH
    return 0;
}

    virtual double __cdecl Determinant(OcvMat* src)
{
    if (!src) return 0;
    CV4D_TRY return cv::determinant(M(src)); CV4D_CATCH
    return 0;
}

    virtual double __cdecl Dot(OcvMat* a, OcvMat* b)
{
    if (!a || !b) return 0;
    CV4D_TRY return M(a).dot(M(b)); CV4D_CATCH
    return 0;
}

    //------------------------------------------------------------------------------
    // 极坐标 / 幅度
    //------------------------------------------------------------------------------
    virtual void __cdecl Magnitude(OcvMat* x, OcvMat* y, OcvMat* dst)
{
    if (!x || !y || !dst) return;
    CV4D_TRY cv::magnitude(M(x), M(y), M(dst)); CV4D_CATCH
}

    virtual void __cdecl CartToPolar(OcvMat* x, OcvMat* y, OcvMat* mag, OcvMat* angle, int angleInDegrees)
{
    if (!x || !y || !mag || !angle) return;
    CV4D_TRY cv::cartToPolar(M(x), M(y), M(mag), M(angle), angleInDegrees != 0); CV4D_CATCH
}

    virtual void __cdecl PolarToCart(OcvMat* mag, OcvMat* angle, OcvMat* x, OcvMat* y, int angleInDegrees)
{
    if (!mag || !angle || !x || !y) return;
    CV4D_TRY cv::polarToCart(M(mag), M(angle), M(x), M(y), angleInDegrees != 0); CV4D_CATCH
}

    //------------------------------------------------------------------------------
    // 随机数（测试、噪声用）
    //------------------------------------------------------------------------------
    virtual void __cdecl RandU(OcvMat* dst, double lo0, double lo1, double lo2, double lo3,
                                 double hi0, double hi1, double hi2, double hi3)
{
    if (!dst) return;
    CV4D_TRY
        cv::randu(M(dst), cv::Scalar(lo0, lo1, lo2, lo3), cv::Scalar(hi0, hi1, hi2, hi3));
    CV4D_CATCH
}

    virtual void __cdecl RandN(OcvMat* dst, double mean0, double mean1, double mean2, double mean3,
                                 double std0, double std1, double std2, double std3)
{
    if (!dst) return;
    CV4D_TRY
        cv::randn(M(dst), cv::Scalar(mean0, mean1, mean2, mean3), cv::Scalar(std0, std1, std2, std3));
    CV4D_CATCH
}
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvCore* __cdecl CreateOcvCore()
{
    static OcvCore* inst = new OcvCore();
    return inst;
}

// OcvCore 无状态且进程级共享，无需释放（保留符号便于 Delphi 统一写法）
CV4D_API void __cdecl DestroyOcvCore(OcvCore* p)
{
    (void)p;
}
