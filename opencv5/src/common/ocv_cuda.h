//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: ocv_cuda.h
//  说明: CUDA 系列模块的公共定义（OcvGpuMat 包裹类 + 动态加载守门）。
//        与 ocv_common.h 里的 OcvMat 同一套约定：
//        只暴露 virtual __cdecl 方法，无虚析构，DestroySelf() 释放。
//
//  动态加载模型（cv4d::CudaEnsure）:
//    11 个 opencv_cuda*_5.dll 在 build.sh 里用 /DELAYLOAD 链接 —— cv4d.dll
//    启动时不会拉起它们（连带 NPP/cuBLAS/cuFFT）。第一次创建任何 CUDA
//    包装对象时 CudaEnsure() 才会：
//      1) 查 getCudaEnabledDeviceCount()，无设备 -> 不可用；
//      2) 逐个 LoadLibrary 11 个 opencv_cuda*.dll（NPP 等缺失时链上第一个
//         就失败），任何一个加载不了 -> 不可用。
//    不可用时所有 CUDA 工厂返回 nullptr，方法永远不会被调用 ——
//    所以正常路径上不会踩到 delay-load 的 STATUS_DLL_NOT_FOUND。
//    结果是幂等的（gCudaOk 缓存），失败不会反复重试弹窗。
//==============================================================================
#ifndef CV4D_OCV_CUDA_H
#define CV4D_OCV_CUDA_H

#include "ocv_common.h"
#include <opencv2/core/cuda.hpp>

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#  define NOMINMAX
#endif
#include <excpt.h>     // EXCEPTION_EXECUTE_HANDLER（__except 用）

namespace cv4d {
    /// 幂等探测 CUDA 环境（设备 + 11 个模块 DLL 全部可加载）。
    bool CudaEnsure();

    /// CUDA 工厂统一入口：环境不可用 -> nullptr，可用 -> 调各模块的 impl。
    /// f 可以是函数指针或无析构的 lambda（捕获参数用）。
    template <class T, class F>
    T* CudaCreate(F&& f)
    {
        if (!CudaEnsure()) return nullptr;
        __try { return f(); }
        __except (EXCEPTION_EXECUTE_HANDLER) { return nullptr; }
    }
}

//==============================================================================
//  OcvGpuMat : GPU 内存块（对应 cv::cuda::GpuMat）
//    Delphi 端 OcvGpuMat 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvGpuMat
{
public:
    cv::cuda::GpuMat gm;
    OcvGpuMat() {}
    OcvGpuMat(int rows, int cols, int type) : gm(rows, cols, type) {}
    explicit OcvGpuMat(const cv::cuda::GpuMat& g) : gm(g) {}

    cv::cuda::GpuMat& Native() { return gm; }

    // !! DestroySelf 故意不写成 virtual：全工程约定"销毁走 DestroyOcvGpuMat
    //    导出、不占 vtable 槽位"，与 OcvMat/OcvSfm 一致。
    void __cdecl DestroySelf() { delete this; }

    // ---- 基本信息 ----
    virtual int    __cdecl GetRows()      { return gm.rows; }
    virtual int    __cdecl GetCols()      { return gm.cols; }
    virtual int    __cdecl GetType()      { return gm.type(); }
    virtual int    __cdecl GetDepth()     { return gm.depth(); }
    virtual int    __cdecl GetChannels()  { return gm.channels(); }
    virtual int    __cdecl GetElemSize1() { return (int)gm.elemSize1(); }
    virtual int    __cdecl IsEmpty()      { return gm.empty() ? 1 : 0; }
    virtual size_t __cdecl GetTotal()     { return gm.empty() ? 0 : (size_t)gm.rows * gm.cols; }

    // ---- 生命周期 / 上传下载 ----
    virtual void __cdecl Create(int rows, int cols, int type)
    { CV4D_TRY gm.create(rows, cols, type); CV4D_CATCH }

    virtual void __cdecl Release() { CV4D_TRY gm.release(); CV4D_CATCH }

    /// CPU -> GPU（阻塞拷贝）
    virtual void __cdecl Upload(OcvMat* host)
    {
        if (!host) return;
        CV4D_TRY gm.upload(host->Native()); CV4D_CATCH
    }

    /// GPU -> CPU（阻塞拷贝；dst 自动 resize 成 GPU 端尺寸）
    virtual void __cdecl Download(OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY gm.download(dst->Native()); CV4D_CATCH
    }

    /// GPU 内复制
    virtual void __cdecl CopyTo(OcvGpuMat* dst)
    {
        if (!dst) return;
        CV4D_TRY gm.copyTo(dst->Native()); CV4D_CATCH
    }

    /// 整块填充（等价 CPU 侧 SetTo）
    virtual void __cdecl SetTo(double v0, double v1, double v2, double v3)
    { CV4D_TRY gm.setTo(cv::Scalar(v0, v1, v2, v3)); CV4D_CATCH }
};

//------------------------------------------------------------------------------
//  OcvGpuMatVector : OcvGpuMat 的容器（与 OcvMatVector 同一套约定：
//    AddGpu 复制一份进来，容器销毁时 delete 自己持有的元素）
//------------------------------------------------------------------------------
class OcvGpuMatVector : public OcvVectorBase<OcvGpuMat*>
{
public:
    virtual void __cdecl AddGpu(OcvGpuMat* g)
    {
        if (!g) return;
        CV4D_TRY v.push_back(new OcvGpuMat(g->Native())); CV4D_CATCH
    }

    /// 把第 index 个元素的头赋值给 dst（dst 变成同一块显存的视图）
    virtual void __cdecl GetAt(int index, OcvGpuMat* dst)
    {
        if (index < 0 || index >= (int)v.size() || v[index] == nullptr || !dst)
        {
            if (dst) { CV4D_TRY dst->Native().release(); CV4D_CATCH }
            return;
        }
        CV4D_TRY dst->Native() = v[index]->Native(); CV4D_CATCH
    }
};

#endif // CV4D_OCV_CUDA_H
