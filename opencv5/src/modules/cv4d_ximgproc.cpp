//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_ximgproc.cpp   (模块: ximgproc 扩展图像处理)
//------------------------------------------------------------------------------
//  内容:
//    * 保边滤波: guidedFilter / dtFilter / amFilter / jointBilateralFilter /
//      bilateralTextureFilter / rollingGuidanceFilter / fastGlobalSmootherFilter /
//      l0Smooth / weightedMedianFilter / edgePreservingFilter
//    * 二值化与形态: niBlackThreshold / thinning / anisotropicDiffusion
//    * 直线与边缘: OcvFastLineDetector / OcvStructuredEdgeDetection / OcvEdgeBoxes
//    * 分割: OcvSuperpixelSLIC / OcvGraphSegmentation
//    * 立体: OcvDisparityWLSFilter
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/ximgproc.hpp>

using namespace cv4d;

//==============================================================================
//  保边滤波（自由函数）
//==============================================================================

//==============================================================================
//  二值化 / 形态 / 其它
//==============================================================================
/// binarizationMethod: BINARIZATION_NIBLACK / _SAUVOLA / _WOLF / _NICK

/// thinningType: THINNING_ZHANGSUEN / THINNING_GUOHALL

/// 结果写入 ellipses（每行 5 列：中心 x, y, 长短轴, 角度）

//==============================================================================
//  OcvFastLineDetector
//==============================================================================
class OcvFastLineDetector
{
public:
    cv::Ptr<cv::ximgproc::FastLineDetector> d;

    void __cdecl DestroySelf() { delete this; }

    /// 输出 lines 为 CV_32FC4：每个元素是一条线段 (x1,y1,x2,y2)。
    /// 注意 OpenCV 5 里形状可能是 1xN（不是旧版的 Nx1），
    /// 所以线段数请用 GetTotal，元素位置按 rows/cols 展开。
    virtual void __cdecl Detect(OcvMat* image, OcvMat* lines)
    {
        if (!image || !lines) return;
        CV4D_TRY d->detect(M(image), M(lines)); CV4D_CATCH
    }

    /// drawArrow: 是否画箭头；color 为 BGR
    virtual void __cdecl DrawSegments(OcvMat* image, OcvMat* lines, int drawArrow,
                                      double b, double g, double r, int thickness)
    {
        if (!image || !lines) return;
        CV4D_TRY
            d->drawSegments(M(image), M(lines), drawArrow != 0, cv::Scalar(b, g, r), thickness);
        CV4D_CATCH
    }
};

CV4D_API OcvFastLineDetector* __cdecl CreateOcvFastLineDetector(int lengthThreshold,
                                                               double distanceThreshold,
                                                               double cannyTh1, double cannyTh2,
                                                               int cannyApertureSize, int doMerge)
{
    CV4D_TRY
        OcvFastLineDetector* o = new OcvFastLineDetector();
        o->d = cv::ximgproc::createFastLineDetector(
                   lengthThreshold, (float)distanceThreshold, cannyTh1, cannyTh2,
                   cannyApertureSize, doMerge != 0);
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvFastLineDetector(OcvFastLineDetector* p) { if (p) p->DestroySelf(); }

//==============================================================================
//  OcvStructuredEdgeDetection（需要 model.yml.gz）
//==============================================================================
class OcvStructuredEdgeDetection
{
public:
    cv::Ptr<cv::ximgproc::StructuredEdgeDetection> d;

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl DetectEdges(OcvMat* src, OcvMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY d->detectEdges(M(src), M(dst)); CV4D_CATCH
    }

    virtual void __cdecl ComputeOrientation(OcvMat* src, OcvMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY d->computeOrientation(M(src), M(dst)); CV4D_CATCH
    }

    virtual void __cdecl EdgesNms(OcvMat* edgeImage, OcvMat* orientationImage, OcvMat* dst,
                                  int r, int s, double m, int isParallel)
    {
        if (!edgeImage || !orientationImage || !dst) return;
        CV4D_TRY
            d->edgesNms(M(edgeImage), M(orientationImage), M(dst), r, s, (float)m,
                        isParallel != 0);
        CV4D_CATCH
    }
};

CV4D_API OcvStructuredEdgeDetection* __cdecl CreateOcvStructuredEdgeDetection(const char* model)
{
    CV4D_TRY
        OcvStructuredEdgeDetection* o = new OcvStructuredEdgeDetection();
        o->d = cv::ximgproc::createStructuredEdgeDetection(model ? model : "");
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvStructuredEdgeDetection(OcvStructuredEdgeDetection* p)
{ if (p) p->DestroySelf(); }

//==============================================================================
//  OcvEdgeBoxes
//==============================================================================
class OcvEdgeBoxes
{
public:
    cv::Ptr<cv::ximgproc::EdgeBoxes> e;

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl GetBoundingBoxes(OcvMat* edgeMap, OcvMat* orientationMap,
                                          OcvRectVector* boxes, OcvFloatVector* scores)
    {
        if (!edgeMap || !orientationMap || !boxes) return;
        CV4D_TRY
            std::vector<cv::Rect> bs;
            std::vector<float>    sc;
            e->getBoundingBoxes(M(edgeMap), M(orientationMap), bs, sc);
            boxes->v.clear();
            boxes->v.reserve(bs.size());
            for (size_t i = 0; i < bs.size(); ++i) boxes->v.push_back(From(bs[i]));
            if (scores) scores->v = sc;
        CV4D_CATCH
    }

    virtual void __cdecl SetMaxBoxes(int v) { CV4D_TRY e->setMaxBoxes(v); CV4D_CATCH }
    virtual int  __cdecl GetMaxBoxes() { CV4D_TRY return e->getMaxBoxes(); CV4D_CATCH return 0; }
    virtual void __cdecl SetMinScore(double v) { CV4D_TRY e->setMinScore((float)v); CV4D_CATCH }
    virtual void __cdecl SetAlpha(double v) { CV4D_TRY e->setAlpha((float)v); CV4D_CATCH }
    virtual void __cdecl SetBeta(double v) { CV4D_TRY e->setBeta((float)v); CV4D_CATCH }
    virtual void __cdecl SetEta(double v) { CV4D_TRY e->setEta((float)v); CV4D_CATCH }
    virtual void __cdecl SetMinBoxArea(double v) { CV4D_TRY e->setMinBoxArea((float)v); CV4D_CATCH }
    virtual void __cdecl SetMaxAspectRatio(double v) { CV4D_TRY e->setMaxAspectRatio((float)v); CV4D_CATCH }
    virtual void __cdecl SetGamma(double v) { CV4D_TRY e->setGamma((float)v); CV4D_CATCH }
};

CV4D_API OcvEdgeBoxes* __cdecl CreateOcvEdgeBoxes(double alpha, double beta, double eta,
                                                  double minScore, int maxBoxes,
                                                  double edgeMinMag, double edgeMergeThr,
                                                  double clusterMinMag, double maxAspectRatio,
                                                  double minBoxArea, double gamma)
{
    CV4D_TRY
        OcvEdgeBoxes* o = new OcvEdgeBoxes();
        o->e = cv::ximgproc::createEdgeBoxes((float)alpha, (float)beta, (float)eta,
                                             (float)minScore, maxBoxes,
                                             (float)edgeMinMag, (float)edgeMergeThr,
                                             (float)clusterMinMag, (float)maxAspectRatio,
                                             (float)minBoxArea, (float)gamma);
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvEdgeBoxes(OcvEdgeBoxes* p) { if (p) p->DestroySelf(); }

//==============================================================================
//  OcvSuperpixelSLIC
//==============================================================================
class OcvSuperpixelSLIC
{
public:
    cv::Ptr<cv::ximgproc::SuperpixelSLIC> s;

    void __cdecl DestroySelf() { delete this; }

    virtual int  __cdecl GetNumberOfSuperpixels()
    { CV4D_TRY return s->getNumberOfSuperpixels(); CV4D_CATCH return 0; }

    virtual void __cdecl Iterate(int numIterations)
    { CV4D_TRY s->iterate(numIterations); CV4D_CATCH }

    virtual void __cdecl GetLabels(OcvMat* labels)
    { CV4D_TRY if (labels) s->getLabels(M(labels)); CV4D_CATCH }

    virtual void __cdecl GetLabelContourMask(OcvMat* image, int thickLine)
    { CV4D_TRY if (image) s->getLabelContourMask(M(image), thickLine != 0); CV4D_CATCH }

    virtual void __cdecl EnforceLabelConnectivity(int minElementSize)
    { CV4D_TRY s->enforceLabelConnectivity(minElementSize); CV4D_CATCH }
};

CV4D_API OcvSuperpixelSLIC* __cdecl CreateOcvSuperpixelSLIC(OcvMat* image, int algorithm,
                                                           int regionSize, double ruler)
{
    if (!image) return nullptr;
    CV4D_TRY
        OcvSuperpixelSLIC* o = new OcvSuperpixelSLIC();
        o->s = cv::ximgproc::createSuperpixelSLIC(M(image), algorithm, regionSize, (float)ruler);
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvSuperpixelSLIC(OcvSuperpixelSLIC* p) { if (p) p->DestroySelf(); }

//==============================================================================
//  OcvGraphSegmentation
//==============================================================================
class OcvGraphSegmentation
{
public:
    cv::Ptr<cv::ximgproc::segmentation::GraphSegmentation> g;

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl ProcessImage(OcvMat* src, OcvMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY g->processImage(M(src), M(dst)); CV4D_CATCH
    }

    virtual void   __cdecl SetSigma(double v) { CV4D_TRY g->setSigma(v); CV4D_CATCH }
    virtual double __cdecl GetSigma() { CV4D_TRY return g->getSigma(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetK(double v) { CV4D_TRY g->setK((float)v); CV4D_CATCH }
    virtual double __cdecl GetK() { CV4D_TRY return g->getK(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetMinSize(int v) { CV4D_TRY g->setMinSize(v); CV4D_CATCH }
    virtual int    __cdecl GetMinSize() { CV4D_TRY return g->getMinSize(); CV4D_CATCH return 0; }
};

CV4D_API OcvGraphSegmentation* __cdecl CreateOcvGraphSegmentation(double sigma, double k,
                                                                 int minSize)
{
    CV4D_TRY
        OcvGraphSegmentation* o = new OcvGraphSegmentation();
        o->g = cv::ximgproc::segmentation::createGraphSegmentation(sigma, (float)k, minSize);
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvGraphSegmentation(OcvGraphSegmentation* p) { if (p) p->DestroySelf(); }

//==============================================================================
//  OcvDisparityWLSFilter
//==============================================================================
class OcvDisparityWLSFilter
{
public:
    cv::Ptr<cv::ximgproc::DisparityWLSFilter> f;

    void __cdecl DestroySelf() { delete this; }

    /// dispR 可传 nil
    virtual void __cdecl Filter(OcvMat* dispL, OcvMat* leftView, OcvMat* dst, OcvMat* dispR)
    {
        if (!dispL || !leftView || !dst) return;
        CV4D_TRY
            f->filter(M(dispL), M(leftView), M(dst), dispR ? M(dispR) : cv::noArray());
        CV4D_CATCH
    }

    virtual void   __cdecl SetLambda(double v) { CV4D_TRY f->setLambda(v); CV4D_CATCH }
    virtual double __cdecl GetLambda() { CV4D_TRY return f->getLambda(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetSigmaColor(double v) { CV4D_TRY f->setSigmaColor(v); CV4D_CATCH }
    virtual double __cdecl GetSigmaColor() { CV4D_TRY return f->getSigmaColor(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetLRCthresh(int v) { CV4D_TRY f->setLRCthresh(v); CV4D_CATCH }
    virtual void   __cdecl SetDepthDiscontinuityRadius(int v)
    { CV4D_TRY f->setDepthDiscontinuityRadius(v); CV4D_CATCH }

    virtual void __cdecl GetConfidenceMap(OcvMat* dst)
    { CV4D_TRY if (dst) M(dst) = f->getConfidenceMap(); CV4D_CATCH }

    virtual void __cdecl GetROI(OcvRect* dst)
    {
        CV4D_TRY
            if (!dst) return;
            *dst = From(f->getROI());
        CV4D_CATCH
    }
};

CV4D_API OcvDisparityWLSFilter* __cdecl CreateOcvDisparityWLSFilter(int useConfidence)
{
    CV4D_TRY
        OcvDisparityWLSFilter* o = new OcvDisparityWLSFilter();
        o->f = cv::ximgproc::createDisparityWLSFilterGeneric(useConfidence != 0);
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvDisparityWLSFilter(OcvDisparityWLSFilter* p)
{ if (p) p->DestroySelf(); }

//==============================================================================
//  OcvXImgProc : XimgProc 模块的纯函数集合
//    Delphi 端 OcvXImgProc 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvXImgProc
{
public:
    virtual void __cdecl GuidedFilter(OcvMat* guide, OcvMat* src, OcvMat* dst,
                                            int radius, double eps, int dDepth, double scale
    )
    {
        if (!guide || !src || !dst) return;
        CV4D_TRY cv::ximgproc::guidedFilter(M(guide), M(src), M(dst), radius, eps, dDepth, scale); CV4D_CATCH
    }
    virtual void __cdecl DtFilter(OcvMat* guide, OcvMat* src, OcvMat* dst,
                                        double sigmaSpatial, double sigmaColor,
                                        int mode, int numIters
    )
    {
        if (!guide || !src || !dst) return;
        CV4D_TRY
            cv::ximgproc::dtFilter(M(guide), M(src), M(dst), sigmaSpatial, sigmaColor, mode, numIters);
        CV4D_CATCH
    }
    virtual void __cdecl AmFilter(OcvMat* joint, OcvMat* src, OcvMat* dst,
                                        double sigmaS, double sigmaR, int adjustOutliers
    )
    {
        if (!joint || !src || !dst) return;
        CV4D_TRY
            cv::ximgproc::amFilter(M(joint), M(src), M(dst), sigmaS, sigmaR, adjustOutliers != 0);
        CV4D_CATCH
    }
    virtual void __cdecl JointBilateralFilter(OcvMat* joint, OcvMat* src, OcvMat* dst,
                                                    int d, double sigmaColor, double sigmaSpace,
                                                    int borderType
    )
    {
        if (!joint || !src || !dst) return;
        CV4D_TRY
            cv::ximgproc::jointBilateralFilter(M(joint), M(src), M(dst), d, sigmaColor, sigmaSpace,
                                               borderType);
        CV4D_CATCH
    }
    virtual void __cdecl BilateralTextureFilter(OcvMat* src, OcvMat* dst,
                                                      int fr, int numIter,
                                                      double sigmaAlpha, double sigmaAvg
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::ximgproc::bilateralTextureFilter(M(src), M(dst), fr, numIter, sigmaAlpha, sigmaAvg);
        CV4D_CATCH
    }
    virtual void __cdecl RollingGuidanceFilter(OcvMat* src, OcvMat* dst,
                                                     int d, double sigmaColor, double sigmaSpace,
                                                     int numOfIter, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::ximgproc::rollingGuidanceFilter(M(src), M(dst), d, sigmaColor, sigmaSpace,
                                                numOfIter, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl FastGlobalSmootherFilter(OcvMat* guide, OcvMat* src, OcvMat* dst,
                                                        double lambda, double sigmaColor,
                                                        double lambdaAttenuation, int numIter
    )
    {
        if (!guide || !src || !dst) return;
        CV4D_TRY
            cv::ximgproc::fastGlobalSmootherFilter(M(guide), M(src), M(dst), lambda, sigmaColor,
                                                   lambdaAttenuation, numIter);
        CV4D_CATCH
    }
    virtual void __cdecl L0Smooth(OcvMat* src, OcvMat* dst, double lambda, double kappa)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::ximgproc::l0Smooth(M(src), M(dst), lambda, kappa); CV4D_CATCH
    }
    virtual void __cdecl WeightedMedianFilter(OcvMat* joint, OcvMat* src, OcvMat* dst,
                                                    int r, double sigma, int weightType,
                                                    OcvMat* mask
    )
    {
        if (!joint || !src || !dst) return;
        CV4D_TRY
            cv::ximgproc::weightedMedianFilter(M(joint), M(src), M(dst), r, sigma, weightType,
                                               mask ? M(mask) : cv::noArray());
        CV4D_CATCH
    }
    virtual void __cdecl EdgePreservingFilter(OcvMat* src, OcvMat* dst, int d,
                                                    double threshold
    )
    {
        if (!src || !dst) return;
        CV4D_TRY cv::ximgproc::edgePreservingFilter(M(src), M(dst), d, threshold); CV4D_CATCH
    }
    virtual void __cdecl NiBlackThreshold(OcvMat* src, OcvMat* dst, double maxValue,
                                                int type, int blockSize, double k,
                                                int binarizationMethod, double r
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::ximgproc::niBlackThreshold(M(src), M(dst), maxValue, type, blockSize, k,
                                           binarizationMethod, r);
        CV4D_CATCH
    }
    virtual void __cdecl Thinning(OcvMat* src, OcvMat* dst, int thinningType)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::ximgproc::thinning(M(src), M(dst), thinningType); CV4D_CATCH
    }
    virtual void __cdecl AnisotropicDiffusion(OcvMat* src, OcvMat* dst,
                                                    double alpha, double K, int niters
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::ximgproc::anisotropicDiffusion(M(src), M(dst), (float)alpha, (float)K, niters);
        CV4D_CATCH
    }
    virtual void __cdecl CovarianceEstimation(OcvMat* src, OcvMat* dst,
                                                    int windowRows, int windowCols
    )
    {
        if (!src || !dst) return;
        CV4D_TRY cv::ximgproc::covarianceEstimation(M(src), M(dst), windowRows, windowCols); CV4D_CATCH
    }
    virtual void __cdecl PeiLinNormalization(OcvMat* I, OcvMat* T)
    {
        if (!I || !T) return;
        CV4D_TRY cv::ximgproc::PeiLinNormalization(M(I), M(T)); CV4D_CATCH
    }
    virtual int __cdecl FindEllipses(OcvMat* image, OcvMat* ellipses,
                                           double scoreThreshold, double reliabilityThreshold,
                                           double centerDistanceThreshold
    )
    {
        if (!image || !ellipses) return 0;
        CV4D_TRY
            cv::ximgproc::findEllipses(M(image), M(ellipses), (float)scoreThreshold,
                                       (float)reliabilityThreshold, (float)centerDistanceThreshold);
            return M(ellipses).rows;
        CV4D_CATCH
        return -1;
    }
    virtual void __cdecl FastHoughTransform(OcvMat* src, OcvMat* dst, int dstMatDepth,
                                                  int angleRange, int op, int makeSkew
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::ximgproc::FastHoughTransform(M(src), M(dst), dstMatDepth, angleRange, op, makeSkew);
        CV4D_CATCH
    }
    virtual void __cdecl BrightEdges(OcvMat* original, OcvMat* edgeview,
                                           int contrast, int shortrange, int longrange
    )
    {
        if (!original || !edgeview) return;
        CV4D_TRY
            cv::ximgproc::BrightEdges(M(original), M(edgeview), contrast, shortrange, longrange);
        CV4D_CATCH
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvXImgProc* __cdecl CreateOcvXImgProc()
{
    static OcvXImgProc* inst = new OcvXImgProc();
    return inst;
}

// OcvXImgProc 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvXImgProc(OcvXImgProc* p)
{
    (void)p;
}
