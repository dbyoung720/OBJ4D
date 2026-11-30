//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: ocv_bgsub.h   (公共: 背景减除器统一包裹)
//------------------------------------------------------------------------------
//  video 模块的 MOG2 / KNN 和 bgsegm 模块的 MOG / GMG / CNT / GSOC / LSBP
//  都派生自 cv::BackgroundSubtractor，Delphi 侧用同一套虚表最省事：
//     槽位 0 Apply(image, fgmask, learningRate)
//     槽位 1 ApplyToBackground(image, backgroundImage, learningRate)
//     槽位 2 SetHistory(int)
//     槽位 3 SetVarThreshold(double)
//     槽位 4 SetDetectShadows(int)
//  各算法的专有 setter 用 dynamicCast 分发，不是本算法的就静默忽略。
//==============================================================================
#ifndef CV4D_OCV_BGSUB_H
#define CV4D_OCV_BGSUB_H

#include "ocv_common.h"
#include <opencv2/video/background_segm.hpp>
#include <opencv2/bgsegm.hpp>

namespace cv4d
{

class OcvBackgroundSubtractor
{
public:
    OcvBackgroundSubtractor(const cv::Ptr<cv::BackgroundSubtractor>& s) : sub(s) {}

    /// learningRate < 0 表示自动
    virtual void __cdecl Apply(OcvMat* image, OcvMat* fgmask, double learningRate)
    {
        if (!image || !fgmask || !sub) return;
        CV4D_TRY sub->apply(M(image), M(fgmask), learningRate); CV4D_CATCH
    }

    /// 取当前估计出的背景图
    virtual void __cdecl ApplyToBackground(OcvMat* image, OcvMat* backgroundImage,
                                           double learningRate)
    {
        (void)image; (void)learningRate;
        if (!backgroundImage || !sub) return;
        CV4D_TRY sub->getBackgroundImage(M(backgroundImage)); CV4D_CATCH
    }

    virtual void __cdecl SetHistory(int v)
    {
        CV4D_TRY
            if (cv::Ptr<cv::BackgroundSubtractorMOG2> m =
                    sub.dynamicCast<cv::BackgroundSubtractorMOG2>()) { m->setHistory(v); return; }
            if (cv::Ptr<cv::BackgroundSubtractorKNN> k =
                    sub.dynamicCast<cv::BackgroundSubtractorKNN>())  { k->setHistory(v); return; }
            if (cv::Ptr<cv::bgsegm::BackgroundSubtractorMOG> g =
                    sub.dynamicCast<cv::bgsegm::BackgroundSubtractorMOG>()) { g->setHistory(v); return; }
            if (cv::Ptr<cv::bgsegm::BackgroundSubtractorCNT> c =
                    sub.dynamicCast<cv::bgsegm::BackgroundSubtractorCNT>())
            { c->setMinPixelStability(v); return; }
        CV4D_CATCH
    }

    virtual void __cdecl SetVarThreshold(double v)
    {
        CV4D_TRY
            if (cv::Ptr<cv::BackgroundSubtractorMOG2> m =
                    sub.dynamicCast<cv::BackgroundSubtractorMOG2>()) { m->setVarThreshold(v); return; }
            if (cv::Ptr<cv::bgsegm::BackgroundSubtractorGMG> g =
                    sub.dynamicCast<cv::bgsegm::BackgroundSubtractorGMG>())
            { g->setDefaultLearningRate(v); return; }
        CV4D_CATCH
    }

    virtual void __cdecl SetDetectShadows(int v)
    {
        CV4D_TRY
            if (cv::Ptr<cv::BackgroundSubtractorMOG2> m =
                    sub.dynamicCast<cv::BackgroundSubtractorMOG2>())
            { m->setDetectShadows(v != 0); return; }
            if (cv::Ptr<cv::BackgroundSubtractorKNN> k =
                    sub.dynamicCast<cv::BackgroundSubtractorKNN>())
            { k->setDetectShadows(v != 0); return; }
        CV4D_CATCH
    }

    void __cdecl DestroySelf() { delete this; }

    cv::Ptr<cv::BackgroundSubtractor> sub;
};

inline OcvBackgroundSubtractor* WrapSubtractor(const cv::Ptr<cv::BackgroundSubtractor>& s)
{
    return s.empty() ? nullptr : new OcvBackgroundSubtractor(s);
}

} // namespace cv4d

using cv4d::OcvBackgroundSubtractor;

#endif // CV4D_OCV_BGSUB_H
