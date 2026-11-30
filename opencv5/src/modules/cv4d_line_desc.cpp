//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_line_desc.cpp   (模块: line_descriptor 线段特征)
//------------------------------------------------------------------------------
//  内容:
//    * OcvLSDDetector  —— 多尺度 LSD 线段检测，输出 OcvKeyLineVector
//    * OcvKeyLineVector —— std::vector<KeyLine> 的包裹
//
//  KeyLine 结构见 common/ocv_common.h，Delphi 侧对应 cvtype.pas 的 TOcvKeyLine。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/line_descriptor.hpp>

using namespace cv4d;

static_assert(sizeof(OcvKeyLine) == sizeof(cv::line_descriptor::KeyLine),
              "OcvKeyLine layout must match cv::line_descriptor::KeyLine");

namespace
{
    inline OcvKeyLine LineFrom(const cv::line_descriptor::KeyLine& k)
    {
        OcvKeyLine o;
        std::memcpy(&o, &k, sizeof(o));
        return o;
    }
}

//------------------------------------------------------------------------------
// 线段容器
//  槽位 0-5 同 OcvVectorBase，槽位 6 起是本类新增
//------------------------------------------------------------------------------
class OcvKeyLineVector : public OcvVectorBase<OcvKeyLine>
{
public:
    virtual void __cdecl Add(const OcvKeyLine* k)
    {
        if (k) v.push_back(*k);
    }
};

CV4D_API OcvKeyLineVector* __cdecl CreateOcvKeyLineVector()
{
    CV4D_TRY return new OcvKeyLineVector(); CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvKeyLineVector(OcvKeyLineVector* p)
{
    if (p) p->DestroySelf();
}

//------------------------------------------------------------------------------
// LSD 线段检测器
//------------------------------------------------------------------------------
class OcvLSDDetector
{
public:
    cv::Ptr<cv::line_descriptor::LSDDetector> d;

    void __cdecl DestroySelf() { delete this; }

    /// image: CV_8UC1；输出到 keylines（会先清空）
    /// scale: 金字塔缩放系数（默认 0.8，传 2 表示只做单尺度）
    /// numOctaves: 金字塔层数（默认 1）
    virtual void __cdecl Detect(OcvMat* image, OcvKeyLineVector* keylines,
                                int scale, int numOctaves)
    {
        if (!d || !image || !keylines) return;
        CV4D_TRY
            std::vector<cv::line_descriptor::KeyLine> out;
            d->detect(M(image), out, scale, numOctaves);
            keylines->v.clear();
            keylines->v.reserve(out.size());
            for (size_t i = 0; i < out.size(); ++i)
                keylines->v.push_back(LineFrom(out[i]));
        CV4D_CATCH
    }

    /// 把检测到的线段画到 image 上（BGR 三色循环）
    virtual void __cdecl DrawSegments(OcvMat* image, OcvKeyLineVector* keylines)
    {
        if (!image || !keylines) return;
        CV4D_TRY
            std::vector<cv::line_descriptor::KeyLine> ks;
            ks.reserve(keylines->v.size());
            for (size_t i = 0; i < keylines->v.size(); ++i)
            {
                cv::line_descriptor::KeyLine k;
                std::memcpy(&k, &keylines->v[i], sizeof(k));
                ks.push_back(k);
            }
            cv::line_descriptor::drawKeylines(M(image), ks, M(image));
        CV4D_CATCH
    }
};

CV4D_API void __cdecl DestroyOcvLSDDetector(OcvLSDDetector* p)
{
    if (p) p->DestroySelf();
}

CV4D_API OcvLSDDetector* __cdecl CreateOcvLSDDetector()
{
    CV4D_TRY
        OcvLSDDetector* o = new OcvLSDDetector();
        o->d = cv::line_descriptor::LSDDetector::createLSDDetector();
        return o;
    CV4D_CATCH
    return nullptr;
}
