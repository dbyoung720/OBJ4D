//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_code.cpp   (模块: CUDA 视频编解码)
//------------------------------------------------------------------------------
//  说明: cv::cudacodec::VideoReader / VideoWriter 的精简包装。
//        读取：NextFrame 逐帧取 GpuMat（NVDEC 硬解，输出 BGR 或 NV12 surface）；
//        写入：Write 逐帧编码 H264/HEVC。
//        运行前提：显卡带 NVDEC/NVENC 且驱动提供 nvcuvid.dll / nvEncodeAPI；
//        缺失时工厂返回 nullptr（走 CudaCreate 的 SEH 兜底）。
//  Delphi 端各类的方法顺序必须与下面完全一致！
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudacodec.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())

//==============================================================================
//  OcvCudaVideoReader
//==============================================================================
class OcvCudaVideoReader
{
public:
    cv::Ptr<cv::cudacodec::VideoReader> impl;
    void __cdecl DestroySelf() { delete this; }

    /// 取下一帧到 frame；返回 1=成功 0=结束/失败
    virtual int __cdecl NextFrame(OcvGpuMat* frame)
    {
        if (!frame) return 0;
        CV4D_TRY return impl ? (impl->nextFrame(GM(frame)) ? 1 : 0) : 0;
        CV4D_CATCH return 0;
    }

    /// 只推进不取帧；返回 1=成功 0=结束
    virtual int __cdecl Grab()
    { CV4D_TRY return impl ? (impl->grab(cv::cuda::Stream::Null()) ? 1 : 0) : 0; CV4D_CATCH return 0; }

    // VideoReader 没有 release()，析构随 Ptr 归零自动释放

    // ---- FormatInfo 精选字段 ----
    virtual int    __cdecl GetWidth()          { CV4D_TRY return impl ? impl->format().width : 0; CV4D_CATCH return 0; }
    virtual int    __cdecl GetHeight()         { CV4D_TRY return impl ? impl->format().height : 0; CV4D_CATCH return 0; }
    virtual double __cdecl GetFps()            { CV4D_TRY return impl ? impl->format().fps : 0; CV4D_CATCH return 0; }
    virtual int    __cdecl GetSurfaceFormat()  { CV4D_TRY return impl ? (int)impl->format().surfaceFormat : -1; CV4D_CATCH return -1; }
    virtual int    __cdecl GetBitDepthMinus8() { CV4D_TRY return impl ? impl->format().nBitDepthMinus8 : -1; CV4D_CATCH return -1; }
    virtual int    __cdecl GetValid()          { CV4D_TRY return impl ? (impl->format().valid ? 1 : 0) : 0; CV4D_CATCH return 0; }

    /// 设置输出色彩格式（ColorFormat 枚举值）；返回 1=成功
    virtual int __cdecl SetColorFormat(int colorFormat)
    { CV4D_TRY return impl ? (impl->set((cv::cudacodec::ColorFormat)colorFormat) ? 1 : 0) : 0; CV4D_CATCH return 0; }
};

//==============================================================================
//  OcvCudaVideoWriter
//==============================================================================
class OcvCudaVideoWriter
{
public:
    cv::Ptr<cv::cudacodec::VideoWriter> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Write(OcvGpuMat* frame)
    { CV4D_TRY if (impl && frame) impl->write(GM(frame)); CV4D_CATCH }

    virtual void __cdecl Release() { CV4D_TRY if (impl) impl->release(); CV4D_CATCH }
};

//==============================================================================
//  工厂导出
//==============================================================================
CV4D_API OcvCudaVideoReader* __cdecl CreateOcvCudaVideoReader(const char* filename)
{
    return CudaCreate<OcvCudaVideoReader>([&]() {
        CV4D_TRY { if (!filename) return (OcvCudaVideoReader*)nullptr;
                   OcvCudaVideoReader* w = new OcvCudaVideoReader();
                   w->impl = cv::cudacodec::createVideoReader(std::string(filename));
                   return w; } CV4D_CATCH return (OcvCudaVideoReader*)nullptr;
    });
}

CV4D_API OcvCudaVideoWriter* __cdecl CreateOcvCudaVideoWriter(const char* filename,
                                                              int width, int height,
                                                              int codec, double fps,
                                                              int colorFormat)
{
    return CudaCreate<OcvCudaVideoWriter>([&]() {
        CV4D_TRY { if (!filename) return (OcvCudaVideoWriter*)nullptr;
                   OcvCudaVideoWriter* w = new OcvCudaVideoWriter();
                   w->impl = cv::cudacodec::createVideoWriter(std::string(filename),
                             cv::Size(width, height), (cv::cudacodec::Codec)codec, fps,
                             (cv::cudacodec::ColorFormat)colorFormat);
                   return w; } CV4D_CATCH return (OcvCudaVideoWriter*)nullptr;
    });
}

//------------------------------------------------------------------------------
//  销毁导出
//------------------------------------------------------------------------------
CV4D_API void __cdecl DestroyOcvCudaVideoReader(OcvCudaVideoReader* p) { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaVideoWriter(OcvCudaVideoWriter* p) { if (p) p->DestroySelf(); }
