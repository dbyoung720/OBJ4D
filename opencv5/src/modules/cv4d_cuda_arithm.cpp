//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_arithm.cpp   (模块: CUDA 算术/逻辑/统计)
//------------------------------------------------------------------------------
//  说明: cv::cuda 算术运算的包装。图像一律 OcvGpuMat（显存）；
//        标量参数直接拆成 v0..v3 四个 double，Delphi 侧不用传 record。
//        所有调用走默认流（阻塞语义），见 ocv_cuda.h 头注。
//  Delphi 端 OcvCudaArithm 类的方法顺序必须与下面完全一致！
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudaarithm.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())
#define SC(v0, v1, v2, v3) cv::Scalar(v0, v1, v2, v3)

class OcvCudaArithm
{
public:
    void __cdecl DestroySelf() { delete this; }

    // ---------------- 四则运算 ----------------
    virtual void __cdecl Add(OcvGpuMat* a, OcvGpuMat* b, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::add(GM(a), GM(b), GM(dst)); CV4D_CATCH }

    virtual void __cdecl AddScalar(OcvGpuMat* a, double v0, double v1, double v2, double v3, OcvGpuMat* dst)
    { CV4D_TRY if (a && dst) cv::cuda::add(GM(a), SC(v0, v1, v2, v3), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Subtract(OcvGpuMat* a, OcvGpuMat* b, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::subtract(GM(a), GM(b), GM(dst)); CV4D_CATCH }

    virtual void __cdecl SubtractScalar(OcvGpuMat* a, double v0, double v1, double v2, double v3, OcvGpuMat* dst)
    { CV4D_TRY if (a && dst) cv::cuda::subtract(GM(a), SC(v0, v1, v2, v3), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Multiply(OcvGpuMat* a, OcvGpuMat* b, double scale, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::multiply(GM(a), GM(b), GM(dst), scale); CV4D_CATCH }

    virtual void __cdecl MultiplyScalar(OcvGpuMat* a, double v0, double v1, double v2, double v3,
                                        double scale, OcvGpuMat* dst)
    { CV4D_TRY if (a && dst) cv::cuda::multiply(GM(a), SC(v0, v1, v2, v3), GM(dst), scale); CV4D_CATCH }

    virtual void __cdecl Divide(OcvGpuMat* a, OcvGpuMat* b, double scale, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::divide(GM(a), GM(b), GM(dst), scale); CV4D_CATCH }

    virtual void __cdecl DivideScalar(OcvGpuMat* a, double v0, double v1, double v2, double v3,
                                      double scale, OcvGpuMat* dst)
    { CV4D_TRY if (a && dst) cv::cuda::divide(GM(a), SC(v0, v1, v2, v3), GM(dst), scale); CV4D_CATCH }

    virtual void __cdecl Absdiff(OcvGpuMat* a, OcvGpuMat* b, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::absdiff(GM(a), GM(b), GM(dst)); CV4D_CATCH }

    virtual void __cdecl AbsdiffScalar(OcvGpuMat* a, double v0, double v1, double v2, double v3, OcvGpuMat* dst)
    { CV4D_TRY if (a && dst) cv::cuda::absdiff(GM(a), SC(v0, v1, v2, v3), GM(dst)); CV4D_CATCH }

    virtual void __cdecl AddWeighted(OcvGpuMat* a, double alpha, OcvGpuMat* b, double beta,
                                     double gamma, OcvGpuMat* dst, int dtype)
    { CV4D_TRY if (a && b && dst) cv::cuda::addWeighted(GM(a), alpha, GM(b), beta, gamma, GM(dst), dtype); CV4D_CATCH }

    // ---------------- 一元函数 ----------------
    virtual void __cdecl Abs(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::abs(GM(src), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Sqr(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::sqr(GM(src), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Sqrt(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::sqrt(GM(src), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Exp(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::exp(GM(src), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Log(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::log(GM(src), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Pow(OcvGpuMat* src, double power, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::pow(GM(src), power, GM(dst)); CV4D_CATCH }

    // ---------------- 比较 / 极值 ----------------
    /// cmpop: CMP_EQ=0 CMP_GT=1 CMP_GE=2 CMP_LT=3 CMP_LE=4 CMP_NE=5
    virtual void __cdecl Compare(OcvGpuMat* a, OcvGpuMat* b, int cmpop, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::compare(GM(a), GM(b), GM(dst), cmpop); CV4D_CATCH }

    virtual void __cdecl CompareScalar(OcvGpuMat* a, double v0, double v1, double v2, double v3,
                                       int cmpop, OcvGpuMat* dst)
    { CV4D_TRY if (a && dst) cv::cuda::compare(GM(a), SC(v0, v1, v2, v3), GM(dst), cmpop); CV4D_CATCH }

    virtual void __cdecl Min(OcvGpuMat* a, OcvGpuMat* b, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::min(GM(a), GM(b), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Max(OcvGpuMat* a, OcvGpuMat* b, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::max(GM(a), GM(b), GM(dst)); CV4D_CATCH }

    /// lowerb/upperb 是逐通道上下限；dst 输出 CV_8U
    virtual void __cdecl InRange(OcvGpuMat* src, double l0, double l1, double l2, double l3,
                                 double u0, double u1, double u2, double u3, OcvGpuMat* dst)
    {
        CV4D_TRY if (src && dst)
            cv::cuda::inRange(GM(src), SC(l0, l1, l2, l3), SC(u0, u1, u2, u3), GM(dst));
        CV4D_CATCH
    }

    // ---------------- 位运算 ----------------
    virtual void __cdecl BitwiseNot(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::bitwise_not(GM(src), GM(dst)); CV4D_CATCH }

    virtual void __cdecl BitwiseOr(OcvGpuMat* a, OcvGpuMat* b, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::bitwise_or(GM(a), GM(b), GM(dst)); CV4D_CATCH }

    virtual void __cdecl BitwiseAnd(OcvGpuMat* a, OcvGpuMat* b, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::bitwise_and(GM(a), GM(b), GM(dst)); CV4D_CATCH }

    virtual void __cdecl BitwiseXor(OcvGpuMat* a, OcvGpuMat* b, OcvGpuMat* dst)
    { CV4D_TRY if (a && b && dst) cv::cuda::bitwise_xor(GM(a), GM(b), GM(dst)); CV4D_CATCH }

    /// 每通道移位（v0..v3 对应通道 0..3）
    virtual void __cdecl Rshift(OcvGpuMat* src, int v0, int v1, int v2, int v3, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::rshift(GM(src), cv::Scalar_<int>(v0, v1, v2, v3), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Lshift(OcvGpuMat* src, int v0, int v1, int v2, int v3, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::lshift(GM(src), cv::Scalar_<int>(v0, v1, v2, v3), GM(dst)); CV4D_CATCH }

    // ---------------- 极坐标 / 幅值 ----------------
    virtual void __cdecl Magnitude(OcvGpuMat* x, OcvGpuMat* y, OcvGpuMat* dst)
    { CV4D_TRY if (x && y && dst) cv::cuda::magnitude(GM(x), GM(y), GM(dst)); CV4D_CATCH }

    virtual void __cdecl MagnitudeSqr(OcvGpuMat* x, OcvGpuMat* y, OcvGpuMat* dst)
    { CV4D_TRY if (x && y && dst) cv::cuda::magnitudeSqr(GM(x), GM(y), GM(dst)); CV4D_CATCH }

    virtual void __cdecl Phase(OcvGpuMat* x, OcvGpuMat* y, OcvGpuMat* angle, int angleInDegrees)
    { CV4D_TRY if (x && y && angle) cv::cuda::phase(GM(x), GM(y), GM(angle), angleInDegrees != 0); CV4D_CATCH }

    virtual void __cdecl CartToPolar(OcvGpuMat* x, OcvGpuMat* y, OcvGpuMat* mag,
                                     OcvGpuMat* angle, int angleInDegrees)
    {
        CV4D_TRY if (x && y && mag && angle)
            cv::cuda::cartToPolar(GM(x), GM(y), GM(mag), GM(angle), angleInDegrees != 0);
        CV4D_CATCH
    }

    virtual void __cdecl PolarToCart(OcvGpuMat* mag, OcvGpuMat* angle, OcvGpuMat* x,
                                     OcvGpuMat* y, int angleInDegrees)
    {
        CV4D_TRY if (mag && angle && x && y)
            cv::cuda::polarToCart(GM(mag), GM(angle), GM(x), GM(y), angleInDegrees != 0);
        CV4D_CATCH
    }

    // ---------------- 结构操作 ----------------
    virtual void __cdecl Transpose(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::transpose(GM(src), GM(dst)); CV4D_CATCH }

    /// flipCode: 0 上下翻转 / 1 左右翻转 / -1 双向
    virtual void __cdecl Flip(OcvGpuMat* src, OcvGpuMat* dst, int flipCode)
    { CV4D_TRY if (src && dst) cv::cuda::flip(GM(src), GM(dst), flipCode); CV4D_CATCH }

    virtual void __cdecl CopyMakeBorder(OcvGpuMat* src, OcvGpuMat* dst,
                                        int top, int bottom, int left, int right,
                                        int borderType, double v0, double v1, double v2, double v3)
    {
        CV4D_TRY if (src && dst)
            cv::cuda::copyMakeBorder(GM(src), GM(dst), top, bottom, left, right,
                                     borderType, SC(v0, v1, v2, v3));
        CV4D_CATCH
    }

    /// src 为若干同尺寸单通道 GpuMat，按顺序合成多通道 dst
    virtual void __cdecl Merge(OcvGpuMatVector* src, OcvGpuMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY
            std::vector<cv::cuda::GpuMat> v;
            for (size_t i = 0; i < src->v.size(); ++i)
                if (src->v[i]) v.push_back(src->v[i]->Native());
            cv::cuda::merge(v, GM(dst));
        CV4D_CATCH
    }

    /// src 拆成 n 个单通道 GpuMat（容器会先清空）
    virtual void __cdecl Split(OcvGpuMat* src, OcvGpuMatVector* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY
            std::vector<cv::cuda::GpuMat> v;
            cv::cuda::split(GM(src), v);
            for (size_t i = 0; i < dst->v.size(); ++i) delete dst->v[i];
            dst->v.clear();
            for (size_t i = 0; i < v.size(); ++i) dst->v.push_back(new OcvGpuMat(v[i]));
        CV4D_CATCH
    }

    // ---------------- 统计 ----------------
    /// normType: NORM_L1=2 NORM_L2=4 NORM_INF=1 NORM_HAMMING=6 ...
    virtual double __cdecl Norm(OcvGpuMat* src, int normType)
    { CV4D_TRY return (src) ? cv::cuda::norm(GM(src), normType) : 0.0; CV4D_CATCH return 0.0; }

    virtual double __cdecl NormDiff(OcvGpuMat* a, OcvGpuMat* b, int normType)
    { CV4D_TRY return (a && b) ? cv::cuda::norm(GM(a), GM(b), normType) : 0.0; CV4D_CATCH return 0.0; }

    /// 输出 4 个分量（多通道求和后按通道给）
    virtual void __cdecl Sum(OcvGpuMat* src, double* out4)
    {
        if (!src || !out4) return;
        CV4D_TRY
            cv::Scalar s = cv::cuda::sum(GM(src));
            out4[0] = s[0]; out4[1] = s[1]; out4[2] = s[2]; out4[3] = s[3];
        CV4D_CATCH
    }

    virtual void __cdecl AbsSum(OcvGpuMat* src, double* out4)
    {
        if (!src || !out4) return;
        CV4D_TRY
            cv::Scalar s = cv::cuda::absSum(GM(src));
            out4[0] = s[0]; out4[1] = s[1]; out4[2] = s[2]; out4[3] = s[3];
        CV4D_CATCH
    }

    virtual void __cdecl SqrSum(OcvGpuMat* src, double* out4)
    {
        if (!src || !out4) return;
        CV4D_TRY
            cv::Scalar s = cv::cuda::sqrSum(GM(src));
            out4[0] = s[0]; out4[1] = s[1]; out4[2] = s[2]; out4[3] = s[3];
        CV4D_CATCH
    }

    virtual int __cdecl CountNonZero(OcvGpuMat* src)
    { CV4D_TRY return (src) ? cv::cuda::countNonZero(GM(src)) : 0; CV4D_CATCH return 0; }

    virtual void __cdecl MinMax(OcvGpuMat* src, double* minVal, double* maxVal)
    {
        if (!src) return;
        CV4D_TRY
            double lo = 0, hi = 0;
            cv::cuda::minMax(GM(src), &lo, &hi);
            if (minVal) *minVal = lo;
            if (maxVal) *maxVal = hi;
        CV4D_CATCH
    }

    /// minLocXY/maxLocXY 各输出 (x, y) 两个 int
    virtual void __cdecl MinMaxLoc(OcvGpuMat* src, double* minVal, double* maxVal,
                                   int* minLocXY, int* maxLocXY)
    {
        if (!src) return;
        CV4D_TRY
            double lo = 0, hi = 0;
            cv::Point plo, phi;
            cv::cuda::minMaxLoc(GM(src), &lo, &hi, &plo, &phi);
            if (minVal)   *minVal = lo;
            if (maxVal)   *maxVal = hi;
            if (minLocXY) { minLocXY[0] = plo.x; minLocXY[1] = plo.y; }
            if (maxLocXY) { maxLocXY[0] = phi.x; maxLocXY[1] = phi.y; }
        CV4D_CATCH
    }

    /// mean/stddev 各输出 4 分量
    virtual void __cdecl MeanStdDev(OcvGpuMat* src, double* mean4, double* stddev4)
    {
        if (!src) return;
        CV4D_TRY
            cv::Scalar m, s;
            cv::cuda::meanStdDev(GM(src), m, s);
            if (mean4)   { mean4[0] = m[0];   mean4[1] = m[1];   mean4[2] = m[2];   mean4[3] = m[3]; }
            if (stddev4) { stddev4[0] = s[0]; stddev4[1] = s[1]; stddev4[2] = s[2]; stddev4[3] = s[3]; }
        CV4D_CATCH
    }

    /// dim: 0 按行 -> 1xN；1 按列 -> Nx1；reduceOp: REDUCE_SUM=0 MIN=1 MAX=2 AVG=3
    virtual void __cdecl Reduce(OcvGpuMat* src, OcvGpuMat* dst, int dim, int reduceOp, int dtype)
    { CV4D_TRY if (src && dst) cv::cuda::reduce(GM(src), GM(dst), dim, reduceOp, dtype); CV4D_CATCH }

    virtual void __cdecl Normalize(OcvGpuMat* src, double alpha, double beta, int normType,
                                   int dtype, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::normalize(GM(src), GM(dst), alpha, beta, normType, dtype); CV4D_CATCH }

    virtual void __cdecl Integral(OcvGpuMat* src, OcvGpuMat* sum)
    { CV4D_TRY if (src && sum) cv::cuda::integral(GM(src), GM(sum)); CV4D_CATCH }

    virtual void __cdecl SqrIntegral(OcvGpuMat* src, OcvGpuMat* sqsum)
    { CV4D_TRY if (src && sqsum) cv::cuda::sqrIntegral(GM(src), GM(sqsum)); CV4D_CATCH }

    // ---------------- 矩阵 / 频域 ----------------
    virtual void __cdecl Gemm(OcvGpuMat* a, OcvGpuMat* b, double alpha, OcvGpuMat* c,
                              double beta, OcvGpuMat* dst, int flags)
    {
        CV4D_TRY if (a && b && dst)
            cv::cuda::gemm(GM(a), GM(b), alpha, c ? GM(c) : cv::cuda::GpuMat(), beta, GM(dst), flags);
        CV4D_CATCH
    }

    virtual void __cdecl Threshold(OcvGpuMat* src, OcvGpuMat* dst, double thresh,
                                   double maxval, int type)
    { CV4D_TRY if (src && dst) cv::cuda::threshold(GM(src), GM(dst), thresh, maxval, type); CV4D_CATCH }
};

//==============================================================================
//  LUT / DFT / Convolution
//==============================================================================
class OcvCudaLookUpTable
{
public:
    cv::Ptr<cv::cuda::LookUpTable> impl;
    void __cdecl DestroySelf() { delete this; }
    virtual void __cdecl Transform(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (impl && src && dst) impl->transform(GM(src), GM(dst)); CV4D_CATCH }
};

class OcvCudaDft
{
public:
    cv::Ptr<cv::cuda::DFT> impl;
    void __cdecl DestroySelf() { delete this; }
    virtual void __cdecl Compute(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (impl && src && dst) impl->compute(GM(src), GM(dst)); CV4D_CATCH }
};

class OcvCudaConvolution
{
public:
    cv::Ptr<cv::cuda::Convolution> impl;
    void __cdecl DestroySelf() { delete this; }
    /// ccorr: 1=相关 0=卷积
    virtual void __cdecl Convolve(OcvGpuMat* image, OcvGpuMat* templ, OcvGpuMat* result, int ccorr)
    { CV4D_TRY if (impl && image && templ && result) impl->convolve(GM(image), GM(templ), GM(result), ccorr != 0); CV4D_CATCH }
};

//==============================================================================
//  工厂导出
//==============================================================================
static OcvCudaArithm* CreateArithmImpl()
{ CV4D_TRY return new OcvCudaArithm(); CV4D_CATCH return nullptr; }

CV4D_API OcvCudaArithm* __cdecl CreateOcvCudaArithm()
{ return cv4d::CudaCreate<OcvCudaArithm>(&CreateArithmImpl); }
CV4D_API void __cdecl DestroyOcvCudaArithm(OcvCudaArithm* p) { if (p) p->DestroySelf(); }

static OcvCudaLookUpTable* CreateLutImpl(OcvMat* lut)
{
    CV4D_TRY
        if (!lut) return nullptr;
        cv::Ptr<cv::cuda::LookUpTable> p = cv::cuda::createLookUpTable(lut->Native());
        if (!p) return nullptr;
        OcvCudaLookUpTable* w = new OcvCudaLookUpTable();
        w->impl = p;
        return w;
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvCudaLookUpTable* __cdecl CreateOcvCudaLookUpTable(OcvMat* lut)
{ return cv4d::CudaCreate<OcvCudaLookUpTable>([&]() { return CreateLutImpl(lut); }); }
CV4D_API void __cdecl DestroyOcvCudaLookUpTable(OcvCudaLookUpTable* p) { if (p) p->DestroySelf(); }

static OcvCudaDft* CreateDftImpl(int w, int h, int flags)
{
    CV4D_TRY
        cv::Ptr<cv::cuda::DFT> p = cv::cuda::createDFT(cv::Size(w, h), flags);
        if (!p) return nullptr;
        OcvCudaDft* w = new OcvCudaDft();
        w->impl = p;
        return w;
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvCudaDft* __cdecl CreateOcvCudaDft(int w, int h, int flags)
{ return cv4d::CudaCreate<OcvCudaDft>([&]() { return CreateDftImpl(w, h, flags); }); }
CV4D_API void __cdecl DestroyOcvCudaDft(OcvCudaDft* p) { if (p) p->DestroySelf(); }

static OcvCudaConvolution* CreateConvImpl(int blockSize)
{
    CV4D_TRY
        cv::Ptr<cv::cuda::Convolution> p =
            cv::cuda::createConvolution(blockSize > 0 ? cv::Size(blockSize, blockSize) : cv::Size());
        if (!p) return nullptr;
        OcvCudaConvolution* w = new OcvCudaConvolution();
        w->impl = p;
        return w;
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvCudaConvolution* __cdecl CreateOcvCudaConvolution(int blockSize)
{ return cv4d::CudaCreate<OcvCudaConvolution>([&]() { return CreateConvImpl(blockSize); }); }
CV4D_API void __cdecl DestroyOcvCudaConvolution(OcvCudaConvolution* p) { if (p) p->DestroySelf(); }
