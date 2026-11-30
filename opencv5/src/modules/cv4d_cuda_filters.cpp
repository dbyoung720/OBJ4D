//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_filters.cpp   (模块: CUDA 滤波)
//------------------------------------------------------------------------------
//  说明: cv::cuda::Filter 的统一包装。OpenCV 把 13 种滤波全部塞进一个
//        Filter 接口（createXxx 返回 Ptr<Filter>），这里同样只用一个
//        OcvCudaFilter 类 + 一组工厂导出，Delphi 侧声明非常省事。
//  Delphi 端 OcvCudaFilter 类的方法顺序必须与下面完全一致！
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudafilters.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())

class OcvCudaFilter
{
public:
    cv::Ptr<cv::cuda::Filter> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Apply(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (impl && src && dst) impl->apply(GM(src), GM(dst)); CV4D_CATCH }
};

//------------------------------------------------------------------------------
//  工厂：每个 createXxx 一个导出。省略了带默认值的 anchor(-1,-1) 与
//  borderVal(Scalar::all(0))；需要自定义 kernel 的用 CPU Mat 传入。
//------------------------------------------------------------------------------
static OcvCudaFilter* Wrap(cv::Ptr<cv::cuda::Filter> p)
{
    if (!p) return nullptr;
    OcvCudaFilter* w = new OcvCudaFilter();
    w->impl = p;
    return w;
}

//------------------------------------------------------------------------------
static OcvCudaFilter* f_box_impl(int srcType, int dstType, int kw, int kh, int borderMode)
{
    CV4D_TRY return Wrap(cv::cuda::createBoxFilter(srcType, dstType, cv::Size(kw, kh),
                                                   cv::Point(-1, -1), borderMode));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaBoxFilter(int srcType, int dstType, int kw, int kh, int borderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_box_impl(srcType, dstType, kw, kh, borderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_linear_impl(int srcType, int dstType, OcvMat* kernel, int borderMode)
{
    CV4D_TRY return kernel ? Wrap(cv::cuda::createLinearFilter(srcType, dstType, kernel->Native(),
                                             cv::Point(-1, -1), borderMode)) : nullptr;
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaLinearFilter(int srcType, int dstType, OcvMat* kernel, int borderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_linear_impl(srcType, dstType, kernel, borderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_lap_impl(int srcType, int dstType, int ksize, double scale)
{
    CV4D_TRY return Wrap(cv::cuda::createLaplacianFilter(srcType, dstType, ksize, scale));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaLaplacianFilter(int srcType, int dstType, int ksize, double scale)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_lap_impl(srcType, dstType, ksize, scale); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_seplin_impl(int srcType, int dstType, OcvMat* rowK, OcvMat* colK,
                                    int rowBorderMode, int colBorderMode)
{
    CV4D_TRY return (rowK && colK)
        ? Wrap(cv::cuda::createSeparableLinearFilter(srcType, dstType, rowK->Native(), colK->Native(),
                                                     cv::Point(-1, -1), rowBorderMode, colBorderMode))
        : nullptr;
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaSeparableLinearFilter(int srcType, int dstType,
        OcvMat* rowKernel, OcvMat* colKernel, int rowBorderMode, int colBorderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_seplin_impl(srcType, dstType, rowKernel, colKernel,
                                                                     rowBorderMode, colBorderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_sobel_impl(int srcType, int dstType, int dx, int dy, int ksize,
                                   double scale, int rowBorderMode, int colBorderMode)
{
    CV4D_TRY return Wrap(cv::cuda::createSobelFilter(srcType, dstType, dx, dy, ksize, scale,
                                                     rowBorderMode, colBorderMode));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaSobelFilter(int srcType, int dstType, int dx, int dy,
        int ksize, double scale, int rowBorderMode, int colBorderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_sobel_impl(srcType, dstType, dx, dy, ksize,
                                                                    scale, rowBorderMode, colBorderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_scharr_impl(int srcType, int dstType, int dx, int dy, double scale,
                                    int rowBorderMode, int colBorderMode)
{
    CV4D_TRY return Wrap(cv::cuda::createScharrFilter(srcType, dstType, dx, dy, scale,
                                                      rowBorderMode, colBorderMode));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaScharrFilter(int srcType, int dstType, int dx, int dy,
        double scale, int rowBorderMode, int colBorderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_scharr_impl(srcType, dstType, dx, dy, scale,
                                                                     rowBorderMode, colBorderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_gauss_impl(int srcType, int dstType, int kw, int kh, double sigma1,
                                   double sigma2, int rowBorderMode, int colBorderMode)
{
    CV4D_TRY return Wrap(cv::cuda::createGaussianFilter(srcType, dstType, cv::Size(kw, kh),
                                                        sigma1, sigma2, rowBorderMode, colBorderMode));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaGaussianFilter(int srcType, int dstType, int kw, int kh,
        double sigma1, double sigma2, int rowBorderMode, int colBorderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_gauss_impl(srcType, dstType, kw, kh, sigma1,
                                                                    sigma2, rowBorderMode, colBorderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_morph_impl(int op, int srcType, OcvMat* kernel, int iterations)
{
    CV4D_TRY return kernel ? Wrap(cv::cuda::createMorphologyFilter(op, srcType, kernel->Native(),
                                                 cv::Point(-1, -1), iterations)) : nullptr;
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaMorphologyFilter(int op, int srcType, OcvMat* kernel, int iterations)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_morph_impl(op, srcType, kernel, iterations); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_max_impl(int srcType, int kw, int kh, int borderMode)
{
    CV4D_TRY return Wrap(cv::cuda::createBoxMaxFilter(srcType, cv::Size(kw, kh),
                                                      cv::Point(-1, -1), borderMode));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaBoxMaxFilter(int srcType, int kw, int kh, int borderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_max_impl(srcType, kw, kh, borderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_min_impl(int srcType, int kw, int kh, int borderMode)
{
    CV4D_TRY return Wrap(cv::cuda::createBoxMinFilter(srcType, cv::Size(kw, kh),
                                                      cv::Point(-1, -1), borderMode));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaBoxMinFilter(int srcType, int kw, int kh, int borderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_min_impl(srcType, kw, kh, borderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_rowsum_impl(int srcType, int dstType, int ksize, int anchor, int borderMode)
{
    CV4D_TRY return Wrap(cv::cuda::createRowSumFilter(srcType, dstType, ksize, anchor, borderMode));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaRowSumFilter(int srcType, int dstType, int ksize, int anchor, int borderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_rowsum_impl(srcType, dstType, ksize, anchor, borderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_colsum_impl(int srcType, int dstType, int ksize, int anchor, int borderMode)
{
    CV4D_TRY return Wrap(cv::cuda::createColumnSumFilter(srcType, dstType, ksize, anchor, borderMode));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaColumnSumFilter(int srcType, int dstType, int ksize, int anchor, int borderMode)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_colsum_impl(srcType, dstType, ksize, anchor, borderMode); }); }

//------------------------------------------------------------------------------
static OcvCudaFilter* f_median_impl(int srcType, int windowSize, int partition)
{
    CV4D_TRY return Wrap(cv::cuda::createMedianFilter(srcType, windowSize, partition));
    CV4D_CATCH return nullptr;
}
CV4D_API OcvCudaFilter* __cdecl CreateOcvCudaMedianFilter(int srcType, int windowSize, int partition)
{ return cv4d::CudaCreate<OcvCudaFilter>([&]() { return f_median_impl(srcType, windowSize, partition); }); }

//------------------------------------------------------------------------------
CV4D_API void __cdecl DestroyOcvCudaFilter(OcvCudaFilter* p) { if (p) p->DestroySelf(); }
