//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_quality.cpp   (模块: quality 图像质量评估 IQA)
//------------------------------------------------------------------------------
//  说明: 所有算法统一继承 cv::quality::QualityBase，Delphi 端只用一个
//        OcvQuality 接口，具体算法由工厂决定。
//  典型用法:
//    q := CreateOcvQualitySSIM(ref);
//    q.Compute(cmp, m);          // m: TOcvScalar 逐通道分数
//    q.GetQualityMap(map);       // 可选，部分算法不产生质量图
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/quality.hpp>

using namespace cv4d;

class OcvQuality
{
public:
    OcvQuality(const cv::Ptr<cv::quality::QualityBase>& q) : impl(q) {}

    void __cdecl DestroySelf() { delete this; }

    /// 逐通道质量分数；result.v0..v3 对应 BGRA 各通道（单通道图只看 v0）
    virtual void __cdecl Compute(OcvMat* img, OcvScalar* result)
    {
        if (!impl || !img) return;
        CV4D_TRY
            cv::Scalar s = impl->compute(M(img));
            if (result) *result = From(s);
        CV4D_CATCH
    }

    /// 计算过程中产生的质量图（若算法不支持则为空 Mat）
    virtual void __cdecl GetQualityMap(OcvMat* dst)
    {
        if (!impl || !dst) return;
        CV4D_TRY
            cv::UMat u;
            impl->getQualityMap(u);
            if (u.empty()) dst->Native().release();
            else u.copyTo(dst->Native());
        CV4D_CATCH
    }

    virtual void __cdecl Clear()
    { CV4D_TRY if (impl) impl->clear(); CV4D_CATCH }

    /// 1 = 没有参考图（或已 Clear），0 = 有参考图。
    /// 注意：这里用 int 而不是 bool，避免 x64 下 bool 返回值只写 AL、
    ///       Delphi 侧按 LongBool(4 字节) 读取时高位为垃圾值。
    virtual int __cdecl IsEmpty()
    { CV4D_TRY return (impl.empty() || impl->empty()) ? 1 : 0; CV4D_CATCH return 1; }

    /// 仅 QualityPSNR 有效（其它算法忽略）
    virtual void __cdecl SetMaxPixelValue(double v)
    {
        CV4D_TRY
            cv::Ptr<cv::quality::QualityPSNR> p =
                impl.dynamicCast<cv::quality::QualityPSNR>();
            if (!p.empty()) p->setMaxPixelValue(v);
        CV4D_CATCH
    }

    /// 仅 QualityPSNR 有效，其它算法返回 0
    virtual double __cdecl GetMaxPixelValue()
    {
        CV4D_TRY
            cv::Ptr<cv::quality::QualityPSNR> p =
                impl.dynamicCast<cv::quality::QualityPSNR>();
            return p.empty() ? 0.0 : p->getMaxPixelValue();
        CV4D_CATCH
        return 0.0;
    }

    cv::Ptr<cv::quality::QualityBase> impl;
};

CV4D_API void __cdecl DestroyOcvQuality(OcvQuality* p) { if (p) p->DestroySelf(); }

/// 结构相似度，1 最好
CV4D_API OcvQuality* __cdecl CreateOcvQualitySSIM(OcvMat* ref)
{
    CV4D_TRY return new OcvQuality(cv::quality::QualitySSIM::create(M(ref))); CV4D_CATCH
    return nullptr;
}

/// 峰值信噪比，越大越好；maxPixelValue 一般取 255（8 位图）
CV4D_API OcvQuality* __cdecl CreateOcvQualityPSNR(OcvMat* ref, double maxPixelValue)
{
    CV4D_TRY return new OcvQuality(cv::quality::QualityPSNR::create(M(ref), maxPixelValue)); CV4D_CATCH
    return nullptr;
}

/// 均方误差，0 最好
CV4D_API OcvQuality* __cdecl CreateOcvQualityMSE(OcvMat* ref)
{
    CV4D_TRY return new OcvQuality(cv::quality::QualityMSE::create(M(ref))); CV4D_CATCH
    return nullptr;
}

/// 梯度幅度相似度偏差，1 最好
CV4D_API OcvQuality* __cdecl CreateOcvQualityGMSD(OcvMat* ref)
{
    CV4D_TRY return new OcvQuality(cv::quality::QualityGMSD::create(M(ref))); CV4D_CATCH
    return nullptr;
}

/// 无参考质量评价，需要 BRISQUE 模型与归一化范围文件（opencv_extra 里的 brisque/*.yml）
CV4D_API OcvQuality* __cdecl CreateOcvQualityBRISQUE(const char* modelPath, const char* rangePath)
{
    if (!modelPath || !rangePath) return nullptr;
    CV4D_TRY
        return new OcvQuality(cv::quality::QualityBRISQUE::create(modelPath, rangePath));
    CV4D_CATCH
    return nullptr;
}
