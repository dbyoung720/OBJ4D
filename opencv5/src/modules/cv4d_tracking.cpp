//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_tracking.cpp   (模块: tracking 目标跟踪)
//------------------------------------------------------------------------------
//  内容:
//    * OcvTracker —— 所有跟踪器的统一接口（Init / Update / GetTrackingScore）
//    * 工厂: MIL / KCF / CSRT / DaSiamRPN / Nano / Vit
//
//  说明: OpenCV 5 中 Tracker 基类与 MIL / DaSiamRPN / Nano / Vit 位于 video 模块
//        （opencv2/video/tracking.hpp），KCF / CSRT 位于 contrib 的 tracking 模块，
//        但它们在 Delphi 侧用法完全一致，因此这里统一包成 OcvTracker。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/video/tracking.hpp>
#include <opencv2/tracking.hpp>

using namespace cv4d;

class OcvTracker
{
public:
    cv::Ptr<cv::Tracker> t;

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Init(OcvMat* image, int x, int y, int w, int h)
    {
        if (!image || !t) return;
        CV4D_TRY t->init(M(image), cv::Rect(x, y, w, h)); CV4D_CATCH
    }

    /// 返回 1 表示跟踪成功，outRect 写入新的目标框
    virtual int __cdecl Update(OcvMat* image, OcvRect* outRect)
    {
        if (!image || !t) return 0;
        CV4D_TRY
            cv::Rect r;
            bool ok = t->update(M(image), r);
            if (ok && outRect) *outRect = From(r);
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    virtual float __cdecl GetTrackingScore()
    {
        CV4D_TRY return t ? t->getTrackingScore() : -1.0f; CV4D_CATCH
        return -1.0f;
    }
};

CV4D_API void __cdecl DestroyOcvTracker(OcvTracker* p) { if (p) p->DestroySelf(); }

//--- 传统跟踪器 ---------------------------------------------------------
CV4D_API OcvTracker* __cdecl CreateOcvTrackerMIL()
{
    CV4D_TRY
        OcvTracker* o = new OcvTracker();
        o->t = cv::TrackerMIL::create();
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvTracker* __cdecl CreateOcvTrackerKCF()
{
    CV4D_TRY
        OcvTracker* o = new OcvTracker();
        o->t = cv::TrackerKCF::create();
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvTracker* __cdecl CreateOcvTrackerCSRT()
{
    CV4D_TRY
        OcvTracker* o = new OcvTracker();
        o->t = cv::TrackerCSRT::create();
        return o;
    CV4D_CATCH
    return nullptr;
}

//--- 基于深度学习的跟踪器（需要 onnx 模型）------------------------------
CV4D_API OcvTracker* __cdecl CreateOcvTrackerDaSiamRPN(const char* model,
                                                       const char* kernelCls1,
                                                       const char* kernelR1)
{
    CV4D_TRY
        cv::TrackerDaSiamRPN::Params p;
        p.model      = model ? model : "";
        p.kernel_cls1 = kernelCls1 ? kernelCls1 : "";
        p.kernel_r1   = kernelR1 ? kernelR1 : "";
        OcvTracker* o = new OcvTracker();
        o->t = cv::TrackerDaSiamRPN::create(p);
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvTracker* __cdecl CreateOcvTrackerNano(const char* backbone, const char* neckhead,
                                                  int backendId, int targetId)
{
    CV4D_TRY
        cv::TrackerNano::Params p;
        p.backbone = backbone ? backbone : "";
        p.neckhead = neckhead ? neckhead : "";
        p.backend  = backendId;
        p.target   = targetId;
        OcvTracker* o = new OcvTracker();
        o->t = cv::TrackerNano::create(p);
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvTracker* __cdecl CreateOcvTrackerVit(const char* net, int backendId, int targetId,
                                                 double scoreThreshold)
{
    CV4D_TRY
        cv::TrackerVit::Params p;
        p.net = net ? net : "";
        p.backend = backendId;
        p.target  = targetId;
        p.tracking_score_threshold = (float)scoreThreshold;
        OcvTracker* o = new OcvTracker();
        o->t = cv::TrackerVit::create(p);
        return o;
    CV4D_CATCH
    return nullptr;
}
