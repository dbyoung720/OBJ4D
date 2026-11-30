//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_rapid.cpp   (模块: rapid 无纹理三维目标跟踪)
//------------------------------------------------------------------------------
//  说明: RAPID 通过在轮廓上布搜索线、找边缘来恢复刚体位姿（rvec/tvec）。
//        输入是三维点与三角面片（CAD 模型）以及相机内参 K。
//  典型用法:
//    tr := CreateOcvRapid(pts3d, tris);
//    tr.Compute(img, 10, 15, K, rvec, tvec, crit);
//    // rvec/tvec 是 3x1 CV_64F，首帧可随便给个初值
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/rapid.hpp>

using namespace cv4d;

class OcvRapid
{
public:
    cv::Ptr<cv::rapid::Tracker> impl;

    explicit OcvRapid(const cv::Ptr<cv::rapid::Tracker>& t) : impl(t) {}

    void __cdecl DestroySelf() { delete this; }

    /// 返回成功匹配的搜索线比例（0..1）；rvec/tvec 为 3x1 CV_64F，就地更新
    virtual float __cdecl Compute(OcvMat* img, int num, int len, OcvMat* K,
                                  OcvMat* rvec, OcvMat* tvec, OcvTermCriteria* termcrit)
    {
        if (!impl || !img || !K || !rvec || !tvec) return 0.0f;
        CV4D_TRY
            cv::TermCriteria tc = termcrit ? To(*termcrit)
                                           : cv::TermCriteria(cv::TermCriteria::MAX_ITER
                                                              | cv::TermCriteria::EPS, 5, 1.5);
            return impl->compute(M(img), num, len, M(K), M(rvec), M(tvec), tc);
        CV4D_CATCH
        return 0.0f;
    }

    virtual void __cdecl ClearState()
    { CV4D_TRY if (impl) impl->clearState(); CV4D_CATCH }
};

CV4D_API void __cdecl DestroyOcvRapid(OcvRapid* p) { if (p) p->DestroySelf(); }

/// pts3d: Nx3 CV_32F/CV_64F；tris: Mx3 CV_32S 三角面片索引
CV4D_API OcvRapid* __cdecl CreateOcvRapid(OcvMat* pts3d, OcvMat* tris)
{
    if (!pts3d || !tris) return nullptr;
    CV4D_TRY return new OcvRapid(cv::rapid::Rapid::create(M(pts3d), M(tris))); CV4D_CATCH
    return nullptr;
}

/// OLS 跟踪器：histBins 默认 8，sobelThesh 默认 10
CV4D_API OcvRapid* __cdecl CreateOcvRapidOLS(OcvMat* pts3d, OcvMat* tris,
                                             int histBins, int sobelThesh)
{
    if (!pts3d || !tris) return nullptr;
    CV4D_TRY
        return new OcvRapid(cv::rapid::OLSTracker::create(M(pts3d), M(tris),
                                                          histBins, (uchar)sobelThesh));
    CV4D_CATCH
    return nullptr;
}

/// 函数式接口（无状态），行为与 OcvRapid.Compute 一致
CV4D_API float __cdecl Rapid_Track(OcvMat* img, int num, int len, OcvMat* pts3d, OcvMat* tris,
                                   OcvMat* K, OcvMat* rvec, OcvMat* tvec, double* rmsd)
{
    if (!img || !pts3d || !tris || !K || !rvec || !tvec) return 0.0f;
    CV4D_TRY
        double r = 0.0;
        float f = cv::rapid::rapid(M(img), num, len, M(pts3d), M(tris), M(K),
                                   M(rvec), M(tvec), &r);
        if (rmsd) *rmsd = r;
        return f;
    CV4D_CATCH
    return 0.0f;
}
