//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_bgsegm.cpp   (模块: bgsegm 背景分割)
//------------------------------------------------------------------------------
//  内容:
//    * 背景减除器工厂: MOG / GMG / CNT / GSOC / LSBP
//      （返回统一的 OcvBackgroundSubtractor，见 common/ocv_bgsub.h）
//    * OcvSyntheticSequenceGenerator —— 合成视频序列生成器（演示/测试用）
//
//  说明: MOG2 / KNN 属于 video 模块，工厂在 cv4d_video.cpp，
//        但 Delphi 侧用的是同一个 OcvBackgroundSubtractor 类。
//==============================================================================
#include "../common/ocv_common.h"
#include "../common/ocv_bgsub.h"
#include <opencv2/bgsegm.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
// 背景减除器工厂
//------------------------------------------------------------------------------
CV4D_API OcvBackgroundSubtractor* __cdecl CreateOcvBackgroundSubtractorMOG(
    int history, int nmixtures, double backgroundRatio, double noiseSigma)
{
    CV4D_TRY
        return WrapSubtractor(cv::bgsegm::createBackgroundSubtractorMOG(
            history, nmixtures, backgroundRatio, (float)noiseSigma));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvBackgroundSubtractor* __cdecl CreateOcvBackgroundSubtractorGMG(
    int initializationFrames, double decisionThreshold)
{
    CV4D_TRY
        return WrapSubtractor(cv::bgsegm::createBackgroundSubtractorGMG(
            initializationFrames, decisionThreshold));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvBackgroundSubtractor* __cdecl CreateOcvBackgroundSubtractorCNT(
    int minPixelStability, int useHistory, int maxPixelStability, int isParallel)
{
    CV4D_TRY
        return WrapSubtractor(cv::bgsegm::createBackgroundSubtractorCNT(
            minPixelStability, useHistory != 0, maxPixelStability, isParallel != 0));
    CV4D_CATCH
    return nullptr;
}

/// GSOC（Google Summer of Code 版本）：只暴露最常调的 5 个参数，其余取默认
CV4D_API OcvBackgroundSubtractor* __cdecl CreateOcvBackgroundSubtractorGSOC(
    int mc, int nSamples, double replaceRate, double propagationRate, int hitsThreshold)
{
    CV4D_TRY
        return WrapSubtractor(cv::bgsegm::createBackgroundSubtractorGSOC(
            mc, nSamples, (float)replaceRate, (float)propagationRate, hitsThreshold));
    CV4D_CATCH
    return nullptr;
}

/// LSBP：只暴露最常调的 3 个参数，其余取默认
CV4D_API OcvBackgroundSubtractor* __cdecl CreateOcvBackgroundSubtractorLSBP(
    int mc, int nSamples, int lsbpRadius)
{
    CV4D_TRY
        return WrapSubtractor(cv::bgsegm::createBackgroundSubtractorLSBP(
            mc, nSamples, lsbpRadius));
    CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
// 合成序列生成器
//------------------------------------------------------------------------------
class OcvSyntheticSequenceGenerator
{
public:
    cv::Ptr<cv::bgsegm::SyntheticSequenceGenerator> g;

    void __cdecl DestroySelf() { delete this; }

    /// 取下一帧：frame 为输出视频帧，fgmask 为输出前景掩码
    virtual void __cdecl GetNextFrame(OcvMat* frame, OcvMat* fgmask)
    {
        if (!g || !frame || !fgmask) return;
        CV4D_TRY g->getNextFrame(M(frame), M(fgmask)); CV4D_CATCH
    }
};

CV4D_API void __cdecl DestroyOcvSyntheticSequenceGenerator(OcvSyntheticSequenceGenerator* p)
{
    if (p) p->DestroySelf();
}

CV4D_API OcvSyntheticSequenceGenerator* __cdecl CreateOcvSyntheticSequenceGenerator(
    OcvMat* background, OcvMat* object, double amplitude, double wavelength,
    double wavespeed, double objspeed)
{
    if (!background || !object) return nullptr;
    CV4D_TRY
        OcvSyntheticSequenceGenerator* o = new OcvSyntheticSequenceGenerator();
        o->g = cv::bgsegm::createSyntheticSequenceGenerator(
            M(background), M(object), amplitude, wavelength, wavespeed, objspeed);
        return o;
    CV4D_CATCH
    return nullptr;
}
