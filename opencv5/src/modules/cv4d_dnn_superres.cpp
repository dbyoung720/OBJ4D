//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_superres.cpp   (模块: dnn_superres 基于深度学习的超分辨率)
//------------------------------------------------------------------------------
//  说明: OpenCV 5 的传统 superres 模块已不再提供可用算法，
//        实际使用请走 dnn_superres（EDSR / ESPCN / FSRCNN / LapSRN）。
//  典型用法:
//     sr := CreateOcvDnnSuperRes;
//     sr.ReadModel('ESPCN_x4.pb');
//     sr.SetModel('espcn', 4);
//     sr.Upsample(src, dst);
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/dnn_superres.hpp>

using namespace cv4d;

class OcvDnnSuperRes
{
public:
    cv::Ptr<cv::dnn_superres::DnnSuperResImpl> impl;

    OcvDnnSuperRes()
    {
        impl = cv::dnn_superres::DnnSuperResImpl::create();
    }

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl ReadModel(const char* path)
    { CV4D_TRY if (path) impl->readModel(path); CV4D_CATCH }

    /// algo: "edsr" / "espcn" / "fsrcnn" / "lapsrn"
    virtual void __cdecl SetModel(const char* algo, int scale)
    { CV4D_TRY if (algo) impl->setModel(algo, scale); CV4D_CATCH }

    virtual void __cdecl SetPreferableBackend(int backendId)
    { CV4D_TRY impl->setPreferableBackend(backendId); CV4D_CATCH }

    virtual void __cdecl SetPreferableTarget(int targetId)
    { CV4D_TRY impl->setPreferableTarget(targetId); CV4D_CATCH }

    virtual void __cdecl Upsample(OcvMat* img, OcvMat* result)
    {
        if (!img || !result) return;
        CV4D_TRY impl->upsample(M(img), M(result)); CV4D_CATCH
    }

    virtual int __cdecl GetScale()
    { CV4D_TRY return impl->getScale(); CV4D_CATCH return 0; }

    virtual const char* __cdecl GetAlgorithm()
    { CV4D_TRY return TmpStr(impl->getAlgorithm()); CV4D_CATCH return ""; }
};

CV4D_API OcvDnnSuperRes* __cdecl CreateOcvDnnSuperRes()
{
    CV4D_TRY return new OcvDnnSuperRes(); CV4D_CATCH return nullptr;
}

CV4D_API void __cdecl DestroyOcvDnnSuperRes(OcvDnnSuperRes* p) { if (p) p->DestroySelf(); }
