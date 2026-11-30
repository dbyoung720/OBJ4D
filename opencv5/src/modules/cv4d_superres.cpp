//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_superres.cpp   (模块: superres 经典超分辨率)
//------------------------------------------------------------------------------
//  说明: OpenCV 5 中 superres 模块已被标记为废弃，官方推荐改用 dnn_superres
//        （见 cv4d_dnn_superres.cpp）。这里仍完整封装，保证老代码可移植。
//        算法为 Bilateral TV-L1（Farsiu03 / Mitzel09）。
//  典型用法:
//    src := CreateOcvFrameSourceVideo('in.avi');
//    sr  := CreateOcvSuperResolutionBTVL1();
//    sr.SetScale(4);  sr.SetIterations(180);
//    sr.SetInput(src);
//    while ... do sr.NextFrame(dst);
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/superres.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
//  FrameSource：帧来源（视频 / 摄像头 / 空源）
//------------------------------------------------------------------------------
class OcvFrameSource
{
public:
    explicit OcvFrameSource(const cv::Ptr<cv::superres::FrameSource>& s) : impl(s) {}

    cv::Ptr<cv::superres::FrameSource> impl;

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl NextFrame(OcvMat* frame)
    {
        if (!impl || !frame) return;
        CV4D_TRY impl->nextFrame(M(frame)); CV4D_CATCH
    }

    virtual void __cdecl Reset()
    { CV4D_TRY if (impl) impl->reset(); CV4D_CATCH }
};

CV4D_API void __cdecl DestroyOcvFrameSource(OcvFrameSource* p) { if (p) p->DestroySelf(); }

/// 空帧源：一次返回空 Mat，用于收尾
CV4D_API OcvFrameSource* __cdecl CreateOcvFrameSourceEmpty()
{
    CV4D_TRY return new OcvFrameSource(cv::superres::createFrameSource_Empty()); CV4D_CATCH
    return nullptr;
}

/// 视频文件帧源（走 FFmpeg 后端，需 opencv_videoio_ffmpeg5_64.dll）
CV4D_API OcvFrameSource* __cdecl CreateOcvFrameSourceVideo(const char* fileName)
{
    if (!fileName) return nullptr;
    CV4D_TRY return new OcvFrameSource(cv::superres::createFrameSource_Video(fileName)); CV4D_CATCH
    return nullptr;
}

/// 摄像头帧源
CV4D_API OcvFrameSource* __cdecl CreateOcvFrameSourceCamera(int deviceId)
{
    CV4D_TRY return new OcvFrameSource(cv::superres::createFrameSource_Camera(deviceId)); CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
//  SuperResolution：BTV-L1 超分
//------------------------------------------------------------------------------
class OcvSuperResolution
{
public:
    explicit OcvSuperResolution(const cv::Ptr<cv::superres::SuperResolution>& s) : impl(s) {}

    cv::Ptr<cv::superres::SuperResolution> impl;

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl SetInput(OcvFrameSource* src)
    {
        if (!impl || !src) return;
        CV4D_TRY impl->setInput(src->impl); CV4D_CATCH
    }

    virtual void __cdecl NextFrame(OcvMat* frame)
    {
        if (!impl || !frame) return;
        CV4D_TRY impl->nextFrame(M(frame)); CV4D_CATCH
    }

    virtual void __cdecl Reset()
    { CV4D_TRY if (impl) impl->reset(); CV4D_CATCH }

    virtual void __cdecl CollectGarbage()
    { CV4D_TRY if (impl) impl->collectGarbage(); CV4D_CATCH }

    // ---- 参数（实测默认值：Scale=4, Iterations=180, Tau=1.3, Lambda=0.03,
    //      Alpha=0.7, KernelSize=7, BlurKernelSize=5, BlurSigma=0,
    //      TemporalAreaRadius=4） ----
    virtual void __cdecl SetScale(int v)
    { CV4D_TRY if (impl) impl->setScale(v); CV4D_CATCH }
    virtual int  __cdecl GetScale()
    { CV4D_TRY return impl ? impl->getScale() : 0; CV4D_CATCH return 0; }

    virtual void __cdecl SetIterations(int v)
    { CV4D_TRY if (impl) impl->setIterations(v); CV4D_CATCH }
    virtual int  __cdecl GetIterations()
    { CV4D_TRY return impl ? impl->getIterations() : 0; CV4D_CATCH return 0; }

    virtual void   __cdecl SetTau(double v)
    { CV4D_TRY if (impl) impl->setTau(v); CV4D_CATCH }
    virtual double __cdecl GetTau()
    { CV4D_TRY return impl ? impl->getTau() : 0.0; CV4D_CATCH return 0.0; }

    virtual void   __cdecl SetLambda(double v)
    { CV4D_TRY if (impl) impl->setLambda(v); CV4D_CATCH }
    virtual double __cdecl GetLambda()
    { CV4D_TRY return impl ? impl->getLambda() : 0.0; CV4D_CATCH return 0.0; }

    virtual void   __cdecl SetAlpha(double v)
    { CV4D_TRY if (impl) impl->setAlpha(v); CV4D_CATCH }
    virtual double __cdecl GetAlpha()
    { CV4D_TRY return impl ? impl->getAlpha() : 0.0; CV4D_CATCH return 0.0; }

    virtual void __cdecl SetKernelSize(int v)
    { CV4D_TRY if (impl) impl->setKernelSize(v); CV4D_CATCH }
    virtual int  __cdecl GetKernelSize()
    { CV4D_TRY return impl ? impl->getKernelSize() : 0; CV4D_CATCH return 0; }

    virtual void __cdecl SetBlurKernelSize(int v)
    { CV4D_TRY if (impl) impl->setBlurKernelSize(v); CV4D_CATCH }
    virtual int  __cdecl GetBlurKernelSize()
    { CV4D_TRY return impl ? impl->getBlurKernelSize() : 0; CV4D_CATCH return 0; }

    virtual void   __cdecl SetBlurSigma(double v)
    { CV4D_TRY if (impl) impl->setBlurSigma(v); CV4D_CATCH }
    virtual double __cdecl GetBlurSigma()
    { CV4D_TRY return impl ? impl->getBlurSigma() : 0.0; CV4D_CATCH return 0.0; }

    virtual void __cdecl SetTemporalAreaRadius(int v)
    { CV4D_TRY if (impl) impl->setTemporalAreaRadius(v); CV4D_CATCH }
    virtual int  __cdecl GetTemporalAreaRadius()
    { CV4D_TRY return impl ? impl->getTemporalAreaRadius() : 0; CV4D_CATCH return 0; }
};

CV4D_API void __cdecl DestroyOcvSuperResolution(OcvSuperResolution* p) { if (p) p->DestroySelf(); }

CV4D_API OcvSuperResolution* __cdecl CreateOcvSuperResolutionBTVL1()
{
    CV4D_TRY return new OcvSuperResolution(cv::superres::createSuperResolution_BTVL1()); CV4D_CATCH
    return nullptr;
}
