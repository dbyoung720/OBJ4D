//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_saliency.cpp   (模块: saliency 显著性检测)
//------------------------------------------------------------------------------
//  内容:
//    * OcvSaliency —— 所有显著性的统一接口
//        槽位 0 ComputeSaliency(image, saliencyMap)   -> 1 成功
//        槽位 1 ComputeBinaryMap(saliencyMap, binary) -> 1 成功（仅 Static 类支持）
//    * 工厂: SpectralResidual / FineGrained / BinWangApr2014 / ObjectnessBING
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/saliency.hpp>

using namespace cv4d;

class OcvSaliency
{
public:
    OcvSaliency(const cv::Ptr<cv::saliency::Saliency>& s) : sal(s) {}

    void __cdecl DestroySelf() { delete this; }

    /// 输出与输入同尺寸的 CV_8UC1 显著图
    virtual int __cdecl ComputeSaliency(OcvMat* image, OcvMat* saliencyMap)
    {
        if (!sal || !image || !saliencyMap) return 0;
        CV4D_TRY
            bool ok = sal->computeSaliency(M(image), M(saliencyMap));
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    /// 把显著图二值化（只有 StaticSaliency 子类实现了这一步）
    virtual int __cdecl ComputeBinaryMap(OcvMat* saliencyMap, OcvMat* binaryMap)
    {
        if (!sal || !saliencyMap || !binaryMap) return 0;
        CV4D_TRY
            cv::Ptr<cv::saliency::StaticSaliency> st =
                sal.dynamicCast<cv::saliency::StaticSaliency>();
            if (st.empty()) return 0;
            bool ok = st->computeBinaryMap(M(saliencyMap), M(binaryMap));
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    cv::Ptr<cv::saliency::Saliency> sal;
};

CV4D_API void __cdecl DestroyOcvSaliency(OcvSaliency* p)
{
    if (p) p->DestroySelf();
}

CV4D_API OcvSaliency* __cdecl CreateOcvSaliencySpectralResidual()
{
    CV4D_TRY return new OcvSaliency(cv::saliency::StaticSaliencySpectralResidual::create()); CV4D_CATCH
    return nullptr;
}

CV4D_API OcvSaliency* __cdecl CreateOcvSaliencyFineGrained()
{
    CV4D_TRY return new OcvSaliency(cv::saliency::StaticSaliencyFineGrained::create()); CV4D_CATCH
    return nullptr;
}

CV4D_API OcvSaliency* __cdecl CreateOcvSaliencyBinWangApr2014()
{
    CV4D_TRY return new OcvSaliency(cv::saliency::MotionSaliencyBinWangApr2014::create()); CV4D_CATCH
    return nullptr;
}

CV4D_API OcvSaliency* __cdecl CreateOcvSaliencyObjectnessBING()
{
    CV4D_TRY return new OcvSaliency(cv::saliency::ObjectnessBING::create()); CV4D_CATCH
    return nullptr;
}
