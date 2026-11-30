//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_phase_unwrapping.cpp   (模块: phase_unwrapping 相位解包裹)
//------------------------------------------------------------------------------
//  说明: 把 -pi..pi 的包裹相位还原成连续相位。提供直方图法实现，
//        输入输出都是 CV_32FC1 单通道图。
//  典型用法:
//    pu := CreateOcvHistogramPhaseUnwrapping(w, h);
//    pu.UnwrapPhaseMap(wrapped, unwrapped);
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/phase_unwrapping.hpp>

using namespace cv4d;

class OcvPhaseUnwrapping
{
public:
    cv::Ptr<cv::phase_unwrapping::HistogramPhaseUnwrapping> impl;

    explicit OcvPhaseUnwrapping(const cv::Ptr<cv::phase_unwrapping::HistogramPhaseUnwrapping>& p)
        : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    /// wrappedPhaseMap / unwrappedPhaseMap: CV_32FC1；shadowMask 可为 nil
    virtual void __cdecl UnwrapPhaseMap(OcvMat* wrappedPhaseMap, OcvMat* unwrappedPhaseMap,
                                        OcvMat* shadowMask)
    {
        if (!impl || !wrappedPhaseMap || !unwrappedPhaseMap) return;
        CV4D_TRY
            impl->unwrapPhaseMap(M(wrappedPhaseMap), M(unwrappedPhaseMap),
                                 shadowMask ? cv::_InputArray(M(shadowMask)) : cv::noArray());
        CV4D_CATCH
    }

    /// 由包裹相位图算出的可靠性图（直方图法专属）
    virtual void __cdecl GetInverseReliabilityMap(OcvMat* reliabilityMap)
    {
        if (!impl || !reliabilityMap) return;
        CV4D_TRY impl->getInverseReliabilityMap(M(reliabilityMap)); CV4D_CATCH
    }
};

CV4D_API void __cdecl DestroyOcvPhaseUnwrapping(OcvPhaseUnwrapping* p) { if (p) p->DestroySelf(); }

/// histThresh 默认 3*pi^2；smallBins 默认 10；largeBins 默认 5
CV4D_API OcvPhaseUnwrapping* __cdecl CreateOcvHistogramPhaseUnwrapping(
    int width, int height, float histThresh, int nbrOfSmallBins, int nbrOfLargeBins)
{
    CV4D_TRY
        cv::phase_unwrapping::HistogramPhaseUnwrapping::Params pr;
        pr.width = width;
        pr.height = height;
        pr.histThresh = histThresh;
        pr.nbrOfSmallBins = nbrOfSmallBins;
        pr.nbrOfLargeBins = nbrOfLargeBins;
        return new OcvPhaseUnwrapping(
            cv::phase_unwrapping::HistogramPhaseUnwrapping::create(pr));
    CV4D_CATCH
    return nullptr;
}
