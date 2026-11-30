//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_warping.cpp   (模块: CUDA 几何变换)
//------------------------------------------------------------------------------
//  说明: cv::cuda::warping（GPU 缩放/仿射/透视/金字塔）。
//    cv::cuda 里没有对应的类，这一组全是无状态函数，按工程约定收进
//    Facade 类 OcvCudaWarping（工厂 CreateOcvCudaWarping 只是 new 空对象）。
//    矩阵 M 是 CPU 侧的 OcvMat（OpenCV 签名就是 InputArray 传 Mat），
//    图像用 OcvGpuMat（显存）。
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudawarping.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())
#define HM(p) ((p)->Native())

//==============================================================================
//  OcvCudaWarping : 无状态几何变换函数集合
//    Delphi 端 OcvCudaWarping 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvCudaWarping
{
public:
    void __cdecl DestroySelf() { delete this; }

    /// xmap/ymmap 都是 CV_32FC1 的 GpuMat（可用 BuildWarpAffineMaps 生成）
    virtual void __cdecl Remap(OcvGpuMat* src, OcvGpuMat* xmap, OcvGpuMat* ymap,
                               OcvGpuMat* dst, int flags, int borderMode,
                               double v0, double v1, double v2, double v3)
    {
        if (!src || !xmap || !ymap || !dst) return;
        CV4D_TRY
            cv::cuda::remap(GM(src), GM(dst), GM(xmap), GM(ymap),
                            flags, borderMode, cv::Scalar(v0, v1, v2, v3));
        CV4D_CATCH
    }

    virtual void __cdecl Resize(OcvGpuMat* src, OcvGpuMat* dst,
                                int w, int h, double fx, double fy, int interpolation)
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::cuda::resize(GM(src), GM(dst), cv::Size(w, h), fx, fy, interpolation);
        CV4D_CATCH
    }

    /// M 为 CPU 侧 2x3 CV_32F/64F 矩阵；dst 尺寸 (w,h)
    virtual void __cdecl WarpAffine(OcvGpuMat* src, OcvMat* M, OcvGpuMat* dst,
                                    int w, int h, int flags, int borderMode,
                                    double v0, double v1, double v2, double v3)
    {
        if (!src || !M || !dst) return;
        CV4D_TRY
            cv::cuda::warpAffine(GM(src), GM(dst), HM(M), cv::Size(w, h),
                                 flags, borderMode, cv::Scalar(v0, v1, v2, v3));
        CV4D_CATCH
    }

    /// 输出 xmap/ymap 为 CV_32FC1 GpuMat
    virtual void __cdecl BuildWarpAffineMaps(OcvMat* M, int inverse, int w, int h,
                                             OcvGpuMat* xmap, OcvGpuMat* ymap)
    {
        if (!M || !xmap || !ymap) return;
        CV4D_TRY
            cv::cuda::buildWarpAffineMaps(HM(M), inverse != 0, cv::Size(w, h),
                                          GM(xmap), GM(ymap));
        CV4D_CATCH
    }

    /// M 为 CPU 侧 3x3 CV_64F 矩阵
    virtual void __cdecl WarpPerspective(OcvGpuMat* src, OcvMat* M, OcvGpuMat* dst,
                                         int w, int h, int flags, int borderMode,
                                         double v0, double v1, double v2, double v3)
    {
        if (!src || !M || !dst) return;
        CV4D_TRY
            cv::cuda::warpPerspective(GM(src), GM(dst), HM(M), cv::Size(w, h),
                                      flags, borderMode, cv::Scalar(v0, v1, v2, v3));
        CV4D_CATCH
    }

    virtual void __cdecl BuildWarpPerspectiveMaps(OcvMat* M, int inverse, int w, int h,
                                                  OcvGpuMat* xmap, OcvGpuMat* ymap)
    {
        if (!M || !xmap || !ymap) return;
        CV4D_TRY
            cv::cuda::buildWarpPerspectiveMaps(HM(M), inverse != 0, cv::Size(w, h),
                                               GM(xmap), GM(ymap));
        CV4D_CATCH
    }

    virtual void __cdecl Rotate(OcvGpuMat* src, OcvGpuMat* dst, int w, int h,
                                double angle, double xShift, double yShift, int interpolation)
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::cuda::rotate(GM(src), GM(dst), cv::Size(w, h), angle, xShift, yShift, interpolation);
        CV4D_CATCH
    }

    virtual void __cdecl PyrDown(OcvGpuMat* src, OcvGpuMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::cuda::pyrDown(GM(src), GM(dst)); CV4D_CATCH
    }

    virtual void __cdecl PyrUp(OcvGpuMat* src, OcvGpuMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::cuda::pyrUp(GM(src), GM(dst)); CV4D_CATCH
    }
};

//==============================================================================
//  工厂导出
//    SEH 外层兜 delay-load 的 STATUS_DLL_NOT_FOUND（没装 CUDA 运行时）；
//    C++ 异常由内层实现函数的 CV4D_TRY 兜。两层各管各的，不能合并。
//==============================================================================
static OcvCudaWarping* CreateWarpingImpl()
{ CV4D_TRY return new OcvCudaWarping(); CV4D_CATCH return nullptr; }

CV4D_API OcvCudaWarping* __cdecl CreateOcvCudaWarping()
{ return cv4d::CudaCreate<OcvCudaWarping>(&CreateWarpingImpl); }

CV4D_API void __cdecl DestroyOcvCudaWarping(OcvCudaWarping* p)
{ if (p) p->DestroySelf(); }
