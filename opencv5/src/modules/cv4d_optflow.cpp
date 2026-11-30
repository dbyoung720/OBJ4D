//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_optflow.cpp   (模块: optflow —— 稠密光流 / 运动模板)
//------------------------------------------------------------------------------
//  包含：
//    · 稠密光流统一包裹 OcvDenseOpticalFlow（Farneback / SimpleFlow / DeepFlow /
//      SparseToDense / PCAFlow）
//    · 带参数的专用类：OcvOptFlowTVL1 / OcvOptFlowDIS / OcvOptFlowVar /
//      OcvOptFlowRLOF   （各自 getter/setter 齐全）
//    · 自由函数：CalcOpticalFlowSF / SparseToDense / Read-WriteOpticalFlow
//    · 运动模板：UpdateMotionHistory / CalcMotionGradient /
//      CalcGlobalOrientation / SegmentMotion
//
//  虚表约定：每个类**互不继承**（避免派生类槽位错位），
//            DestroySelf 为非虚函数，销毁走各自的 DestroyOcvXxx 导出。
//==============================================================================
#include "../common/ocv_common.h"

#include <opencv2/optflow.hpp>
#include <opencv2/optflow/motempl.hpp>
#include <opencv2/optflow/pcaflow.hpp>
#include <opencv2/optflow/rlofflow.hpp>
#include <opencv2/video/tracking.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
//  公共虚表片段：稠密光流都实现 DenseOpticalFlow::calc / collectGarbage
//------------------------------------------------------------------------------
// flow 输出与输入同尺寸的 CV_32FC2（u,v）
#define CV4D_FLOW_CALC                                                         \
    virtual void __cdecl Calc(OcvMat* I0, OcvMat* I1, OcvMat* flow)             \
    {                                                                          \
        if (!I0 || !I1 || !flow) return;                                        \
        CV4D_TRY                                                                \
            if (M(flow).empty()) M(flow).create(M(I0).size(), CV_32FC2);        \
            p->calc(M(I0), M(I1), M(flow));                                     \
        CV4D_CATCH                                                              \
    }                                                                          \
    virtual void __cdecl CollectGarbage()                                       \
    {                                                                          \
        CV4D_TRY p->collectGarbage(); CV4D_CATCH                               \
    }

// getter / setter 生成（返回值统一用 int / double / float）
#define CV4D_GS_INT(NAME)                                                      \
    virtual int  __cdecl Get##NAME()   { CV4D_TRY return p->get##NAME(); CV4D_CATCH return 0; } \
    virtual void __cdecl Set##NAME(int v) { CV4D_TRY p->set##NAME(v); CV4D_CATCH }

#define CV4D_GS_DBL(NAME)                                                      \
    virtual double __cdecl Get##NAME() { CV4D_TRY return p->get##NAME(); CV4D_CATCH return 0; } \
    virtual void   __cdecl Set##NAME(double v) { CV4D_TRY p->set##NAME(v); CV4D_CATCH }

#define CV4D_GS_FLT(NAME)                                                      \
    virtual float __cdecl Get##NAME() { CV4D_TRY return p->get##NAME(); CV4D_CATCH return 0; } \
    virtual void  __cdecl Set##NAME(float v) { CV4D_TRY p->set##NAME(v); CV4D_CATCH }

#define CV4D_GS_BOOL(NAME)                                                     \
    virtual int  __cdecl Get##NAME() { CV4D_TRY return p->get##NAME() ? 1 : 0; CV4D_CATCH return 0; } \
    virtual void __cdecl Set##NAME(int v) { CV4D_TRY p->set##NAME(v != 0); CV4D_CATCH }

namespace cv4d
{

//==============================================================================
//  通用稠密光流（Farneback / SimpleFlow / DeepFlow / SparseToDense / PCAFlow）
//==============================================================================
class OcvDenseOpticalFlow
{
public:
    OcvDenseOpticalFlow(const cv::Ptr<cv::DenseOpticalFlow>& f) : p(f) {}

    void __cdecl DestroySelf() { delete this; }

    CV4D_FLOW_CALC

    cv::Ptr<cv::DenseOpticalFlow> p;
};

//==============================================================================
//  Dual TV-L1
//==============================================================================
class OcvOptFlowTVL1
{
public:
    OcvOptFlowTVL1(const cv::Ptr<cv::optflow::DualTVL1OpticalFlow>& f) : p(f) {}

    void __cdecl DestroySelf() { delete this; }

    CV4D_FLOW_CALC

    CV4D_GS_DBL(Tau)
    CV4D_GS_DBL(Lambda)
    CV4D_GS_DBL(Theta)
    CV4D_GS_DBL(Gamma)
    CV4D_GS_INT(ScalesNumber)
    CV4D_GS_INT(WarpingsNumber)
    CV4D_GS_DBL(Epsilon)
    CV4D_GS_INT(InnerIterations)
    CV4D_GS_INT(OuterIterations)
    CV4D_GS_BOOL(UseInitialFlow)
    CV4D_GS_DBL(ScaleStep)
    CV4D_GS_INT(MedianFiltering)

    cv::Ptr<cv::optflow::DualTVL1OpticalFlow> p;
};

//==============================================================================
//  DIS（Dense Inverse Search）
//==============================================================================
class OcvOptFlowDIS
{
public:
    OcvOptFlowDIS(const cv::Ptr<cv::DISOpticalFlow>& f) : p(f) {}

    void __cdecl DestroySelf() { delete this; }

    CV4D_FLOW_CALC

    CV4D_GS_INT(FinestScale)
    CV4D_GS_INT(PatchSize)
    CV4D_GS_INT(PatchStride)
    CV4D_GS_INT(GradientDescentIterations)
    CV4D_GS_INT(VariationalRefinementIterations)
    CV4D_GS_FLT(VariationalRefinementAlpha)
    CV4D_GS_FLT(VariationalRefinementDelta)
    CV4D_GS_FLT(VariationalRefinementGamma)
    CV4D_GS_FLT(VariationalRefinementEpsilon)
    CV4D_GS_BOOL(UseMeanNormalization)
    CV4D_GS_BOOL(UseSpatialPropagation)

    cv::Ptr<cv::DISOpticalFlow> p;
};

//==============================================================================
//  Variational Refinement（可作为 DIS 的后处理，也可单独用）
//==============================================================================
class OcvOptFlowVar
{
public:
    OcvOptFlowVar(const cv::Ptr<cv::VariationalRefinement>& f) : p(f) {}

    void __cdecl DestroySelf() { delete this; }

    CV4D_FLOW_CALC

    /// 分别输出 u / v 单通道分量
    virtual void __cdecl CalcUV(OcvMat* I0, OcvMat* I1, OcvMat* flowU, OcvMat* flowV)
    {
        if (!I0 || !I1 || !flowU || !flowV) return;
        CV4D_TRY
            // calcUV 要求 u/v 非空且为 CV_32FC1（与输入同尺寸）
            if (M(flowU).empty()) M(flowU).create(M(I0).size(), CV_32FC1);
            if (M(flowV).empty()) M(flowV).create(M(I0).size(), CV_32FC1);
            p->calcUV(M(I0), M(I1), M(flowU), M(flowV));
        CV4D_CATCH
    }

    CV4D_GS_INT(FixedPointIterations)
    CV4D_GS_INT(SorIterations)
    CV4D_GS_FLT(Omega)
    CV4D_GS_FLT(Alpha)
    CV4D_GS_FLT(Delta)
    CV4D_GS_FLT(Gamma)

    cv::Ptr<cv::VariationalRefinement> p;
};

//==============================================================================
//  Dense RLOF
//==============================================================================
class OcvOptFlowRLOF
{
public:
    OcvOptFlowRLOF(const cv::Ptr<cv::optflow::DenseRLOFOpticalFlow>& f) : p(f) {}

    void __cdecl DestroySelf() { delete this; }

    CV4D_FLOW_CALC

    CV4D_GS_FLT(ForwardBackward)
    CV4D_GS_INT(EPICK)
    CV4D_GS_FLT(EPICSigma)
    CV4D_GS_FLT(EPICLambda)
    CV4D_GS_FLT(FgsLambda)
    CV4D_GS_FLT(FgsSigma)
    CV4D_GS_BOOL(UsePostProc)
    CV4D_GS_BOOL(UseVariationalRefinement)
    CV4D_GS_INT(RICSPSize)
    CV4D_GS_INT(RICSLICType)

    virtual void __cdecl GetGridStep(int* w, int* h)
    {
        CV4D_TRY
            cv::Size s = p->getGridStep();
            if (w) *w = s.width;
            if (h) *h = s.height;
        CV4D_CATCH
    }
    virtual void __cdecl SetGridStep(int w, int h)
    {
        CV4D_TRY p->setGridStep(cv::Size(w, h)); CV4D_CATCH
    }

    cv::Ptr<cv::optflow::DenseRLOFOpticalFlow> p;
};

} // namespace cv4d

//==============================================================================
//  工厂
//==============================================================================
CV4D_API OcvDenseOpticalFlow* __cdecl CreateOcvOptFlowFarneback(
        double pyrScale, int levels, int winsize, int iterations,
        int polyN, double polySigma, int flags)
{
    CV4D_TRY
        cv::Ptr<cv::DenseOpticalFlow> f = cv::FarnebackOpticalFlow::create(
            levels, pyrScale, false, winsize, iterations, polyN, polySigma, flags);
        return new OcvDenseOpticalFlow(f);
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvDenseOpticalFlow* __cdecl CreateOcvOptFlowSimpleFlow()
{
    CV4D_TRY return new OcvDenseOpticalFlow(cv::optflow::createOptFlow_SimpleFlow());
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvDenseOpticalFlow* __cdecl CreateOcvOptFlowDeepFlow()
{
    CV4D_TRY return new OcvDenseOpticalFlow(cv::optflow::createOptFlow_DeepFlow());
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvDenseOpticalFlow* __cdecl CreateOcvOptFlowSparseToDense()
{
    CV4D_TRY return new OcvDenseOpticalFlow(cv::optflow::createOptFlow_SparseToDense());
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvDenseOpticalFlow* __cdecl CreateOcvOptFlowPCAFlow()
{
    CV4D_TRY return new OcvDenseOpticalFlow(cv::optflow::createOptFlow_PCAFlow());
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvOptFlowTVL1* __cdecl CreateOcvOptFlowTVL1()
{
    CV4D_TRY return new OcvOptFlowTVL1(cv::optflow::createOptFlow_DualTVL1());
    CV4D_CATCH
    return nullptr;
}

/// preset: DISOpticalFlow::PRESET_ULTRAFAST(0) / PRESET_FAST(1) / PRESET_MEDIUM(2)
CV4D_API OcvOptFlowDIS* __cdecl CreateOcvOptFlowDIS(int preset)
{
    CV4D_TRY return new OcvOptFlowDIS(cv::DISOpticalFlow::create(preset));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvOptFlowVar* __cdecl CreateOcvOptFlowVar()
{
    CV4D_TRY return new OcvOptFlowVar(cv::VariationalRefinement::create());
    CV4D_CATCH
    return nullptr;
}

/// interpType: 0=INTERP_NEAREST 1=INTERP_LINEAR 2=INTERP_EPIC
CV4D_API OcvOptFlowRLOF* __cdecl CreateOcvOptFlowRLOF(float forwardBackward,
                                                      int gridStepX, int gridStepY)
{
    CV4D_TRY
        cv::Ptr<cv::optflow::DenseRLOFOpticalFlow> f =
            cv::optflow::DenseRLOFOpticalFlow::create(
                cv::Ptr<cv::optflow::RLOFOpticalFlowParameter>(),
                forwardBackward, cv::Size(gridStepX, gridStepY));
        return new OcvOptFlowRLOF(f);
    CV4D_CATCH
    return nullptr;
}

//==============================================================================
//  销毁
//==============================================================================
CV4D_API void __cdecl DestroyOcvDenseOpticalFlow(OcvDenseOpticalFlow* p)
{
    if (p) p->DestroySelf();
}
CV4D_API void __cdecl DestroyOcvOptFlowTVL1(OcvOptFlowTVL1* p)
{
    if (p) p->DestroySelf();
}
CV4D_API void __cdecl DestroyOcvOptFlowDIS(OcvOptFlowDIS* p)
{
    if (p) p->DestroySelf();
}
CV4D_API void __cdecl DestroyOcvOptFlowVar(OcvOptFlowVar* p)
{
    if (p) p->DestroySelf();
}
CV4D_API void __cdecl DestroyOcvOptFlowRLOF(OcvOptFlowRLOF* p)
{
    if (p) p->DestroySelf();
}

//==============================================================================
//  自由函数
//==============================================================================

/// SimpleFlow（完整参数版）。只给前 5 个参数时用下面的 OptFlow_CalcOpticalFlowSFSimple。

/// .flo 读写：失败返回空 Mat / 0

//------------------------------------------------------------------------------
//  运动模板（motempl）
//------------------------------------------------------------------------------

/// boundingRects 输出各运动块的外接矩形（OcvRectVector）

//==============================================================================
//  OcvOptFlow : OptFlow 模块的纯函数集合
//    Delphi 端 OcvOptFlow 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvOptFlow
{
public:
    virtual void __cdecl CalcOpticalFlowSFFull(
        OcvMat* from, OcvMat* to, OcvMat* flow,
        int layers, int averagingBlockSize, int maxFlow,
        double sigmaDist, double sigmaColor, int postprocessWindow,
        double sigmaDistFix, double sigmaColorFix, double occThr,
        int upscaleAveragingRadius, double upscaleSigmaDist,
        double upscaleSigmaColor, double speedUpThr
    )
    {
        if (!from || !to || !flow) return;
        CV4D_TRY
            cv::optflow::calcOpticalFlowSF(M(from), M(to), M(flow),
                layers, averagingBlockSize, maxFlow,
                sigmaDist, sigmaColor, postprocessWindow,
                sigmaDistFix, sigmaColorFix, occThr,
                upscaleAveragingRadius, upscaleSigmaDist,
                upscaleSigmaColor, speedUpThr);
        CV4D_CATCH
    }
    virtual void __cdecl CalcOpticalFlowSF(
        OcvMat* from, OcvMat* to, OcvMat* flow,
        int layers, int averagingBlockSize, int maxFlow
    )
    {
        if (!from || !to || !flow) return;
        CV4D_TRY
            cv::optflow::calcOpticalFlowSF(M(from), M(to), M(flow),
                                           layers, averagingBlockSize, maxFlow);
        CV4D_CATCH
    }
    virtual void __cdecl CalcOpticalFlowSparseToDense(
        OcvMat* from, OcvMat* to, OcvMat* flow,
        int gridStep, int k, float sigma,
        int usePostProc, float fgsLambda, float fgsSigma
    )
    {
        if (!from || !to || !flow) return;
        CV4D_TRY
            cv::optflow::calcOpticalFlowSparseToDense(M(from), M(to), M(flow),
                gridStep, k, sigma, usePostProc != 0, fgsLambda, fgsSigma);
        CV4D_CATCH
    }
    virtual OcvMat* __cdecl ReadOpticalFlow(const char* path)
    {
        if (!path) return nullptr;
        CV4D_TRY
            cv::Mat f = cv::readOpticalFlow(std::string(path));
            if (f.empty()) return nullptr;
            return new OcvMat(f);
        CV4D_CATCH
        return nullptr;
    }
    virtual int __cdecl WriteOpticalFlow(const char* path, OcvMat* flow)
    {
        if (!path || !flow) return 0;
        CV4D_TRY return cv::writeOpticalFlow(std::string(path), M(flow)) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl UpdateMotionHistory(OcvMat* silhouette, OcvMat* mhi,
                                                  double timestamp, double duration
    )
    {
        if (!silhouette || !mhi) return;
        CV4D_TRY cv::motempl::updateMotionHistory(M(silhouette), M(mhi), timestamp, duration);
        CV4D_CATCH
    }
    virtual void __cdecl CalcMotionGradient(OcvMat* mhi, OcvMat* mask,
                                                 OcvMat* orientation,
                                                 double delta1, double delta2,
                                                 int apertureSize
    )
    {
        if (!mhi || !mask || !orientation) return;
        CV4D_TRY
            cv::motempl::calcMotionGradient(M(mhi), M(mask), M(orientation),
                                            delta1, delta2, apertureSize);
        CV4D_CATCH
    }
    virtual double __cdecl CalcGlobalOrientation(OcvMat* orientation, OcvMat* mask,
                                                      OcvMat* mhi,
                                                      double timestamp, double duration
    )
    {
        if (!orientation || !mask || !mhi) return 0;
        CV4D_TRY
            return cv::motempl::calcGlobalOrientation(M(orientation), M(mask), M(mhi),
                                                      timestamp, duration);
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl SegmentMotion(OcvMat* mhi, OcvMat* segmask,
                                           OcvRectVector* boundingRects,
                                           double timestamp, double segThresh
    )
    {
        if (!mhi || !segmask) return 0;
        CV4D_TRY
            std::vector<cv::Rect> rects;
            cv::motempl::segmentMotion(M(mhi), M(segmask), rects, timestamp, segThresh);
            if (boundingRects)
            {
                boundingRects->v.clear();
                boundingRects->v.reserve(rects.size());
                for (size_t i = 0; i < rects.size(); ++i)
                {
                    OcvRect r;
                    r.x = rects[i].x; r.y = rects[i].y;
                    r.width = rects[i].width; r.height = rects[i].height;
                    boundingRects->v.push_back(r);
                }
            }
            return (int)rects.size();
        CV4D_CATCH
        return -1;
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvOptFlow* __cdecl CreateOcvOptFlow()
{
    static OcvOptFlow* inst = new OcvOptFlow();
    return inst;
}

// OcvOptFlow 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvOptFlow(OcvOptFlow* p)
{
    (void)p;
}
