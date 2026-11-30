//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_bgsegm.cpp   (模块: CUDA 背景建模)
//------------------------------------------------------------------------------
//  说明: cv::cuda::BackgroundSubtractorMOG / MOG2 的包装。
//        与 CPU 侧 ocv_bgsub.h 同一习惯：Apply(image, fgmask, learningRate)，
//        fgmask 输出 CV_8UC1（255=前景）；GetBackgroundImage 取模型背景图。
//  Delphi 端各类的方法顺序必须与下面完全一致！
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudabgsegm.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())

//==============================================================================
//  OcvCudaBGSubMOG
//==============================================================================
class OcvCudaBGSubMOG
{
public:
    cv::Ptr<cv::cuda::BackgroundSubtractorMOG> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Apply(OcvGpuMat* image, OcvGpuMat* fgmask, double learningRate)
    {
        CV4D_TRY if (impl && image && fgmask)
            impl->apply(GM(image), GM(fgmask), learningRate, cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual void __cdecl ApplyKnown(OcvGpuMat* image, OcvGpuMat* knownFgMask,
                                    OcvGpuMat* fgmask, double learningRate)
    {
        CV4D_TRY if (impl && image && knownFgMask && fgmask)
            impl->apply(GM(image), GM(knownFgMask), GM(fgmask), learningRate, cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual void __cdecl GetBackgroundImage(OcvGpuMat* dst)
    {
        CV4D_TRY if (impl && dst) impl->getBackgroundImage(GM(dst), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual int    __cdecl GetHistory()        { CV4D_TRY return impl ? impl->getHistory() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetHistory(int v)   { CV4D_TRY if (impl) impl->setHistory(v); CV4D_CATCH }
    virtual int    __cdecl GetNMixtures()      { CV4D_TRY return impl ? impl->getNMixtures() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNMixtures(int v) { CV4D_TRY if (impl) impl->setNMixtures(v); CV4D_CATCH }
    virtual double __cdecl GetBackgroundRatio(){ CV4D_TRY return impl ? impl->getBackgroundRatio() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetBackgroundRatio(double v) { CV4D_TRY if (impl) impl->setBackgroundRatio(v); CV4D_CATCH }
    virtual double __cdecl GetNoiseSigma()     { CV4D_TRY return impl ? impl->getNoiseSigma() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNoiseSigma(double v) { CV4D_TRY if (impl) impl->setNoiseSigma(v); CV4D_CATCH }
};

//==============================================================================
//  OcvCudaBGSubMOG2（Zivkovic 改进型）
//==============================================================================
class OcvCudaBGSubMOG2
{
public:
    cv::Ptr<cv::cuda::BackgroundSubtractorMOG2> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Apply(OcvGpuMat* image, OcvGpuMat* fgmask, double learningRate)
    {
        CV4D_TRY if (impl && image && fgmask)
            impl->apply(GM(image), GM(fgmask), learningRate, cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual void __cdecl ApplyKnown(OcvGpuMat* image, OcvGpuMat* knownFgMask,
                                    OcvGpuMat* fgmask, double learningRate)
    {
        CV4D_TRY if (impl && image && knownFgMask && fgmask)
            impl->apply(GM(image), GM(knownFgMask), GM(fgmask), learningRate, cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual void __cdecl GetBackgroundImage(OcvGpuMat* dst)
    {
        CV4D_TRY if (impl && dst) impl->getBackgroundImage(GM(dst), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual int    __cdecl GetHistory()          { CV4D_TRY return impl ? impl->getHistory() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetHistory(int v)     { CV4D_TRY if (impl) impl->setHistory(v); CV4D_CATCH }
    virtual double __cdecl GetVarThreshold()     { CV4D_TRY return impl ? impl->getVarThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetVarThreshold(double v) { CV4D_TRY if (impl) impl->setVarThreshold(v); CV4D_CATCH }
    virtual int    __cdecl GetDetectShadows()    { CV4D_TRY return impl ? (impl->getDetectShadows() ? 1 : 0) : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetDetectShadows(int v){ CV4D_TRY if (impl) impl->setDetectShadows(v != 0); CV4D_CATCH }
    virtual double __cdecl GetShadowThreshold()  { CV4D_TRY return impl ? impl->getShadowThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetShadowThreshold(double v) { CV4D_TRY if (impl) impl->setShadowThreshold(v); CV4D_CATCH }
};

//==============================================================================
//  工厂导出
//==============================================================================
CV4D_API OcvCudaBGSubMOG* __cdecl CreateOcvCudaBGSubMOG(int history, int nmixtures,
                                                        double backgroundRatio, double noiseSigma)
{
    return CudaCreate<OcvCudaBGSubMOG>([&]() {
        CV4D_TRY { OcvCudaBGSubMOG* w = new OcvCudaBGSubMOG();
                   w->impl = cv::cuda::createBackgroundSubtractorMOG(history, nmixtures,
                             backgroundRatio, noiseSigma);
                   return w; } CV4D_CATCH return (OcvCudaBGSubMOG*)nullptr;
    });
}

CV4D_API OcvCudaBGSubMOG2* __cdecl CreateOcvCudaBGSubMOG2(int history, double varThreshold,
                                                          int detectShadows)
{
    return CudaCreate<OcvCudaBGSubMOG2>([&]() {
        CV4D_TRY { OcvCudaBGSubMOG2* w = new OcvCudaBGSubMOG2();
                   w->impl = cv::cuda::createBackgroundSubtractorMOG2(history, varThreshold,
                             detectShadows != 0);
                   return w; } CV4D_CATCH return (OcvCudaBGSubMOG2*)nullptr;
    });
}

//------------------------------------------------------------------------------
//  销毁导出
//------------------------------------------------------------------------------
CV4D_API void __cdecl DestroyOcvCudaBGSubMOG(OcvCudaBGSubMOG* p)   { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaBGSubMOG2(OcvCudaBGSubMOG2* p) { if (p) p->DestroySelf(); }
