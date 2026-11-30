//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_core.cpp   (模块: CUDA 基础 —— GpuMat / 设备查询)
//------------------------------------------------------------------------------
//  说明: OcvGpuMat 类本体在 src/common/ocv_cuda.h，这里只有导出函数。
//
//  动态加载（很重要）:
//    11 个 opencv_cuda*_5.dll 在 build.sh 里全部用 /DELAYLOAD 链接 ——
//    cv4d.dll 本身**不**在进程启动时拉起它们，只有第一次真正调用 CUDA
//    模块的函数时才加载。所以：
//      * 没有 NVIDIA 驱动 / 没有 NPP+cuBLAS 运行时的机器上，
//        cv4d.dll 照常加载，所有 CUDA 工厂函数返回 nil；
//      * 工厂函数统一走 ocv_cuda.h 的 cv4d::CudaCreate()：
//          先查 getCudaEnabledDeviceCount()（core，永远可用），无设备直接 nil；
//          有设备但 opencv_cuda*.dll 缺失 -> delay-load SEH -> __except -> nil。
//
//  流（Stream）约定:
//    所有 CUDA 方法都走 cv::cuda::Stream::Null()（默认流，阻塞语义）。
//    即每次调用都会等 GPU 算完才返回，行为和 CPU 版一致，Delphi 侧不需要
//    理解异步。需要异步流水线的场景以后再考虑暴露 Stream。
//
//  数据流约定:
//    Delphi 侧持有的是 OcvMat（CPU 内存）。典型用法是
//      gm := CreateOcvGpuMat(0, 0, CV_32FC1);
//      gm.Upload(src);        // CPU -> GPU（阻塞拷贝）
//      ... 一串 GPU 操作 ...
//      gm.Download(dst);      // GPU -> CPU（阻塞拷贝）
//    把 upload/download 挪到循环外、多步 GPU 运算串在一起才有加速意义。
//==============================================================================
#include "../common/ocv_cuda.h"

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#  define NOMINMAX
#endif
#include <windows.h>

using namespace cv4d;

//==============================================================================
//  CudaEnsure : 幂等探测 CUDA 环境（设备 + 11 个模块 DLL）
//==============================================================================
namespace cv4d {

static int  gCudaProbed = 0;
static int  gCudaOk     = 0;

static const char* const kCudaDlls[] = {
    "opencv_cudaarithm5.dll",
    "opencv_cudabgsegm5.dll",
    "opencv_cudacodec5.dll",
    "opencv_cudafeatures2d5.dll",
    "opencv_cudafilters5.dll",
    "opencv_cudaimgproc5.dll",
    "opencv_cudalegacy5.dll",
    "opencv_cudaobjdetect5.dll",
    "opencv_cudaoptflow5.dll",
    "opencv_cudastereo5.dll",
    "opencv_cudawarping5.dll",
};

bool CudaEnsure()
{
    if (gCudaProbed) return gCudaOk != 0;
    gCudaProbed = 1;

    // 1) 设备检查。这个函数在 opencv_core5.dll 里，永远可调；
    //    内部已处理驱动缺失的情况（返回 0 / -1）。
    int nDev = 0;
    CV4D_TRY nDev = cv::cuda::getCudaEnabledDeviceCount(); CV4D_CATCH
    if (nDev <= 0) return false;

    // 2) 逐个 LoadLibrary 11 个模块 DLL。任何一个失败（含它依赖的
    //    NPP/cuBLAS/cuFFT 缺失）都判定环境不可用。
    //    这里只加载不调用，所以不会踩 delay-load 的 SEH。
    for (size_t i = 0; i < sizeof(kCudaDlls) / sizeof(kCudaDlls[0]); ++i)
    {
        HMODULE h = LoadLibraryA(kCudaDlls[i]);
        if (!h) { SetError(kCudaDlls[i]); return false; }
    }
    gCudaOk = 1;
    return true;
}

} // namespace cv4d

//==============================================================================
//  导出
//==============================================================================
CV4D_API OcvGpuMat* __cdecl CreateOcvGpuMat(int rows, int cols, int type)
{ CV4D_TRY return new OcvGpuMat(rows, cols, type); CV4D_CATCH return nullptr; }

CV4D_API void __cdecl DestroyOcvGpuMat(OcvGpuMat* p) { if (p) p->DestroySelf(); }

CV4D_API OcvGpuMatVector* __cdecl CreateOcvGpuMatVector()
{ CV4D_TRY return new OcvGpuMatVector(); CV4D_CATCH return nullptr; }

CV4D_API void __cdecl DestroyOcvGpuMatVector(OcvGpuMatVector* p) { if (p) p->DestroySelf(); }

/// 当前进程可见的 CUDA 设备数（0 = 没有 GPU / 没装驱动；与 NPP 运行时无关）
CV4D_API int __cdecl cv4d_CudaDeviceCount()
{ CV4D_TRY return cv::cuda::getCudaEnabledDeviceCount(); CV4D_CATCH return 0; }

/// 设备 0 的名字（TmpStr 环形缓冲，Delphi 侧立即复制）；无设备时返回空串
CV4D_API const char* __cdecl cv4d_CudaDeviceName()
{
    CV4D_TRY
        if (cv::cuda::getCudaEnabledDeviceCount() <= 0) return "";
        return TmpStr(cv::cuda::DeviceInfo(0).name());
    CV4D_CATCH
    return "";
}
