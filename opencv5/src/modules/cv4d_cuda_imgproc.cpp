//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_imgproc.cpp   (模块: CUDA 图像处理)
//------------------------------------------------------------------------------
//  说明: cv::cuda 的颜色空间/直方图/Hough/meanShift/模板匹配/连通域等。
//  Delphi 端 OcvCudaImgproc 与各类的方法顺序必须与下面完全一致！
//  未封装：spatialMoments/Moments（OpenCV 5 新增，签名含未导出的枚举与
//  结构体，等 CPU 侧稳定后再补）。
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudaimgproc.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())
#define SN()  (cv::cuda::Stream::Null())

//==============================================================================
//  OcvCudaImgproc : 无状态函数集合
//==============================================================================
class OcvCudaImgproc
{
public:
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl CvtColor(OcvGpuMat* src, OcvGpuMat* dst, int code, int dcn)
    { CV4D_TRY if (src && dst) cv::cuda::cvtColor(GM(src), GM(dst), code, dcn); CV4D_CATCH }

    virtual void __cdecl Demosaicing(OcvGpuMat* src, OcvGpuMat* dst, int code, int dcn)
    { CV4D_TRY if (src && dst) cv::cuda::demosaicing(GM(src), GM(dst), code, dcn); CV4D_CATCH }

    /// dstOrder: 4 个元素表示新通道顺序（新通道 i = 旧通道 dstOrder[i]）
    virtual void __cdecl SwapChannels(OcvGpuMat* image, int o0, int o1, int o2, int o3)
    {
        CV4D_TRY if (image)
        {
            int order[4] = { o0, o1, o2, o3 };
            cv::cuda::swapChannels(GM(image), order);
        }
        CV4D_CATCH
    }

    virtual void __cdecl GammaCorrection(OcvGpuMat* src, OcvGpuMat* dst, int forward)
    { CV4D_TRY if (src && dst) cv::cuda::gammaCorrection(GM(src), GM(dst), forward != 0); CV4D_CATCH }

    /// alpha_op: ALPHA_OVER=0 ALPHA_IN=1 ALPHA_OUT=2 ALPHA_ATOP=3 ALPHA_XOR=4 ALPHA_PREMUL=5
    virtual void __cdecl AlphaComp(OcvGpuMat* img1, OcvGpuMat* img2, OcvGpuMat* dst, int alphaOp)
    { CV4D_TRY if (img1 && img2 && dst) cv::cuda::alphaComp(GM(img1), GM(img2), GM(dst), alphaOp); CV4D_CATCH }

    /// 单通道 256-bin 直方图，输出 CV_32S 1x256
    virtual void __cdecl CalcHist(OcvGpuMat* src, OcvGpuMat* hist)
    { CV4D_TRY if (src && hist) cv::cuda::calcHist(GM(src), GM(hist)); CV4D_CATCH }

    virtual void __cdecl EqualizeHist(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (src && dst) cv::cuda::equalizeHist(GM(src), GM(dst)); CV4D_CATCH }

    virtual void __cdecl EvenLevels(OcvGpuMat* levels, int nLevels, int lowerLevel, int upperLevel)
    { CV4D_TRY if (levels) cv::cuda::evenLevels(GM(levels), nLevels, lowerLevel, upperLevel); CV4D_CATCH }

    virtual void __cdecl HistEven(OcvGpuMat* src, OcvGpuMat* hist, int histSize,
                                  int lowerLevel, int upperLevel)
    { CV4D_TRY if (src && hist) cv::cuda::histEven(GM(src), GM(hist), histSize, lowerLevel, upperLevel); CV4D_CATCH }

    /// levels 为每 bin 边界（CV_32S 1x(n+1)）
    virtual void __cdecl HistRange(OcvGpuMat* src, OcvGpuMat* hist, OcvGpuMat* levels)
    { CV4D_TRY if (src && hist && levels) cv::cuda::histRange(GM(src), GM(hist), GM(levels)); CV4D_CATCH }

    virtual void __cdecl MeanShiftFiltering(OcvGpuMat* src, OcvGpuMat* dst, int sp, int sr,
                                            OcvTermCriteria crit)
    { CV4D_TRY if (src && dst) cv::cuda::meanShiftFiltering(GM(src), GM(dst), sp, sr, To(crit)); CV4D_CATCH }

    virtual void __cdecl MeanShiftProc(OcvGpuMat* src, OcvGpuMat* dstR, OcvGpuMat* dstSP,
                                       int sp, int sr, OcvTermCriteria crit)
    { CV4D_TRY if (src && dstR && dstSP) cv::cuda::meanShiftProc(GM(src), GM(dstR), GM(dstSP), sp, sr, To(crit)); CV4D_CATCH }

    virtual void __cdecl MeanShiftSegmentation(OcvGpuMat* src, OcvMat* dst, int sp, int sr,
                                               int minsize, OcvTermCriteria crit)
    { CV4D_TRY if (src && dst) cv::cuda::meanShiftSegmentation(GM(src), dst->Native(), sp, sr, minsize, To(crit)); CV4D_CATCH }

    virtual void __cdecl BilateralFilter(OcvGpuMat* src, OcvGpuMat* dst, int kernelSize,
                                         float sigmaColor, float sigmaSpatial, int borderMode)
    { CV4D_TRY if (src && dst) cv::cuda::bilateralFilter(GM(src), GM(dst), kernelSize,
                                                         sigmaColor, sigmaSpatial, borderMode); CV4D_CATCH }

    virtual void __cdecl BlendLinear(OcvGpuMat* img1, OcvGpuMat* img2, OcvGpuMat* w1,
                                     OcvGpuMat* w2, OcvGpuMat* dst)
    { CV4D_TRY if (img1 && img2 && w1 && w2 && dst)
          cv::cuda::blendLinear(GM(img1), GM(img2), GM(w1), GM(w2), GM(dst)); CV4D_CATCH }

    virtual void __cdecl ConnectedComponents(OcvGpuMat* image, OcvGpuMat* labels,
                                             int connectivity, int ltype)
    { CV4D_TRY if (image && labels) cv::cuda::connectedComponents(GM(image), GM(labels),
                                                                 connectivity, ltype); CV4D_CATCH }
};

//==============================================================================
//  各具状态类
//==============================================================================
class OcvCudaClahe
{
public:
    cv::Ptr<cv::cuda::CLAHE> impl;
    void __cdecl DestroySelf() { delete this; }
    virtual void __cdecl Apply(OcvGpuMat* src, OcvGpuMat* dst)
    { CV4D_TRY if (impl && src && dst) impl->apply(GM(src), GM(dst), SN()); CV4D_CATCH }
    virtual void __cdecl SetClipLimit(double clipLimit)
    { CV4D_TRY if (impl) impl->setClipLimit(clipLimit); CV4D_CATCH }
    virtual void __cdecl SetTilesGridSize(int tilesX, int tilesY)
    { CV4D_TRY if (impl) impl->setTilesGridSize(cv::Size(tilesX, tilesY)); CV4D_CATCH }
    virtual void __cdecl CollectGarbage()
    { CV4D_TRY if (impl) impl->collectGarbage(); CV4D_CATCH }
};

class OcvCudaCanny
{
public:
    cv::Ptr<cv::cuda::CannyEdgeDetector> impl;
    void __cdecl DestroySelf() { delete this; }
    virtual void __cdecl Detect(OcvGpuMat* image, OcvGpuMat* edges)
    { CV4D_TRY if (impl && image && edges) impl->detect(GM(image), GM(edges)); CV4D_CATCH }
    virtual void __cdecl DetectDxDy(OcvGpuMat* dx, OcvGpuMat* dy, OcvGpuMat* edges)
    { CV4D_TRY if (impl && dx && dy && edges) impl->detect(GM(dx), GM(dy), GM(edges)); CV4D_CATCH }
    virtual void __cdecl SetLowThreshold(double v)    { CV4D_TRY if (impl) impl->setLowThreshold(v); CV4D_CATCH }
    virtual void __cdecl SetHighThreshold(double v)   { CV4D_TRY if (impl) impl->setHighThreshold(v); CV4D_CATCH }
    virtual void __cdecl SetAppertureSize(int v)      { CV4D_TRY if (impl) impl->setAppertureSize(v); CV4D_CATCH }
    virtual void __cdecl SetL2Gradient(int v)         { CV4D_TRY if (impl) impl->setL2Gradient(v != 0); CV4D_CATCH }
};

class OcvCudaHoughLines
{
public:
    cv::Ptr<cv::cuda::HoughLinesDetector> impl;
    void __cdecl DestroySelf() { delete this; }
    virtual void __cdecl Detect(OcvGpuMat* src, OcvGpuMat* lines)
    { CV4D_TRY if (impl && src && lines) impl->detect(GM(src), GM(lines)); CV4D_CATCH }
    /// d_lines 的结果搬到 CPU（h_lines CV_32FC2，h_votes 可为 nil）
    virtual void __cdecl DownloadResults(OcvGpuMat* dLines, OcvMat* hLines, OcvMat* hVotes)
    { CV4D_TRY if (impl && dLines && hLines)
          impl->downloadResults(GM(dLines), hLines->Native(),
                                hVotes ? hVotes->Native() : cv::noArray()); CV4D_CATCH }
    virtual void __cdecl SetThreshold(int v)  { CV4D_TRY if (impl) impl->setThreshold(v); CV4D_CATCH }
    virtual void __cdecl SetMaxLines(int v)   { CV4D_TRY if (impl) impl->setMaxLines(v); CV4D_CATCH }
};

class OcvCudaHoughSegment
{
public:
    cv::Ptr<cv::cuda::HoughSegmentDetector> impl;
    void __cdecl DestroySelf() { delete this; }
    virtual void __cdecl Detect(OcvGpuMat* src, OcvGpuMat* lines)
    { CV4D_TRY if (impl && src && lines) impl->detect(GM(src), GM(lines)); CV4D_CATCH }
    virtual void __cdecl SetMinLineLength(int v) { CV4D_TRY if (impl) impl->setMinLineLength(v); CV4D_CATCH }
    virtual void __cdecl SetMaxLineGap(int v)    { CV4D_TRY if (impl) impl->setMaxLineGap(v); CV4D_CATCH }
    virtual void __cdecl SetMaxLines(int v)      { CV4D_TRY if (impl) impl->setMaxLines(v); CV4D_CATCH }
    virtual void __cdecl SetThreshold(int v)     { CV4D_TRY if (impl) impl->setThreshold(v); CV4D_CATCH }
};

class OcvCudaHoughCircles
{
public:
    cv::Ptr<cv::cuda::HoughCirclesDetector> impl;
    void __cdecl DestroySelf() { delete this; }
    virtual void __cdecl Detect(OcvGpuMat* src, OcvGpuMat* circles)
    { CV4D_TRY if (impl && src && circles) impl->detect(GM(src), GM(circles)); CV4D_CATCH }
    virtual void __cdecl SetCannyThreshold(int v)   { CV4D_TRY if (impl) impl->setCannyThreshold(v); CV4D_CATCH }
    virtual void __cdecl SetVotesThreshold(int v)   { CV4D_TRY if (impl) impl->setVotesThreshold(v); CV4D_CATCH }
    virtual void __cdecl SetMinRadius(int v)        { CV4D_TRY if (impl) impl->setMinRadius(v); CV4D_CATCH }
    virtual void __cdecl SetMaxRadius(int v)        { CV4D_TRY if (impl) impl->setMaxRadius(v); CV4D_CATCH }
};

class OcvCudaTemplateMatching
{
public:
    cv::Ptr<cv::cuda::TemplateMatching> impl;
    void __cdecl DestroySelf() { delete this; }
    virtual void __cdecl Match(OcvGpuMat* image, OcvGpuMat* templ, OcvGpuMat* result)
    { CV4D_TRY if (impl && image && templ && result) impl->match(GM(image), GM(templ), GM(result)); CV4D_CATCH }
};

class OcvCudaGeneralizedHough
{
public:
    cv::Ptr<cv::GeneralizedHoughBallard> ballard;
    cv::Ptr<cv::GeneralizedHoughGuil>    guil;
    int kind;   // 0=Ballard 1=Guil
    void __cdecl DestroySelf() { delete this; }

    /// templ 用 CPU Mat（内部会转传 GPU）
    virtual void __cdecl SetTemplate(OcvMat* templ, OcvMat* templCenter)
    {
        CV4D_TRY
            if (!templ) return;
            if (kind == 0 && ballard) ballard->setTemplate(templ->Native());
            if (kind == 1 && guil)    guil->setTemplate(templ->Native());
        CV4D_CATCH
    }

    /// positions 输出 CV_32FC4 (x,y,scale,angle)，votes 可为 nil
    virtual void __cdecl Detect(OcvGpuMat* image, OcvMat* positions, OcvMat* votes)
    {
        CV4D_TRY
            if (!image || !positions) return;
            if (kind == 0 && ballard)
                ballard->detect(GM(image), positions->Native(),
                                votes ? votes->Native() : cv::noArray());
            if (kind == 1 && guil)
                guil->detect(GM(image), positions->Native(),
                             votes ? votes->Native() : cv::noArray());
        CV4D_CATCH
    }
    // ---- cv::GeneralizedHough 基类的参数（Ballard/Guil 都有效）----
    virtual void __cdecl SetCannyLowThresh(int v)     { CV4D_TRY if (kind == 0 && ballard) ballard->setCannyLowThresh(v); else if (kind == 1 && guil) guil->setCannyLowThresh(v); CV4D_CATCH }
    virtual void __cdecl SetCannyHighThresh(int v)    { CV4D_TRY if (kind == 0 && ballard) ballard->setCannyHighThresh(v); else if (kind == 1 && guil) guil->setCannyHighThresh(v); CV4D_CATCH }
    virtual void __cdecl SetMinDist(double v)         { CV4D_TRY if (kind == 0 && ballard) ballard->setMinDist(v); else if (kind == 1 && guil) guil->setMinDist(v); CV4D_CATCH }
    virtual void __cdecl SetDp(double v)              { CV4D_TRY if (kind == 0 && ballard) ballard->setDp(v); else if (kind == 1 && guil) guil->setDp(v); CV4D_CATCH }
    virtual void __cdecl SetMaxBufferSize(int v)      { CV4D_TRY if (kind == 0 && ballard) ballard->setMaxBufferSize(v); else if (kind == 1 && guil) guil->setMaxBufferSize(v); CV4D_CATCH }
    // ---- 仅 Ballard 有效（Guil 上调用无效果）----
    virtual void __cdecl SetLevels(int v)             { CV4D_TRY if (kind == 0 && ballard) ballard->setLevels(v); CV4D_CATCH }
    virtual void __cdecl SetVotesThreshold(int v)     { CV4D_TRY if (kind == 0 && ballard) ballard->setVotesThreshold(v); CV4D_CATCH }
};

//==============================================================================
//  工厂导出
//==============================================================================
static OcvCudaImgproc* CreateImgprocImpl()
{ CV4D_TRY return new OcvCudaImgproc(); CV4D_CATCH return nullptr; }
CV4D_API OcvCudaImgproc* __cdecl CreateOcvCudaImgproc()
{ return cv4d::CudaCreate<OcvCudaImgproc>(&CreateImgprocImpl); }
CV4D_API void __cdecl DestroyOcvCudaImgproc(OcvCudaImgproc* p) { if (p) p->DestroySelf(); }

static OcvCudaClahe* CreateClaheImpl(double clipLimit, int tilesX, int tilesY)
{
    CV4D_TRY
        cv::Ptr<cv::cuda::CLAHE> p = cv::cuda::createCLAHE(clipLimit,
            tilesX > 0 && tilesY > 0 ? cv::Size(tilesX, tilesY) : cv::Size(8, 8));
        if (!p) return nullptr;
        OcvCudaClahe* w = new OcvCudaClahe();
        w->impl = p;
        return w;
    CV4D_CATCH
    return nullptr;
}
CV4D_API OcvCudaClahe* __cdecl CreateOcvCudaClahe(double clipLimit, int tilesX, int tilesY)
{ return cv4d::CudaCreate<OcvCudaClahe>([&]() { return CreateClaheImpl(clipLimit, tilesX, tilesY); }); }
CV4D_API void __cdecl DestroyOcvCudaClahe(OcvCudaClahe* p) { if (p) p->DestroySelf(); }

static OcvCudaCanny* CreateCannyImpl(double low, double high, int aperture, int L2)
{
    CV4D_TRY
        cv::Ptr<cv::cuda::CannyEdgeDetector> p = cv::cuda::createCannyEdgeDetector(low, high, aperture, L2 != 0);
        if (!p) return nullptr;
        OcvCudaCanny* w = new OcvCudaCanny();
        w->impl = p;
        return w;
    CV4D_CATCH
    return nullptr;
}
CV4D_API OcvCudaCanny* __cdecl CreateOcvCudaCanny(double lowThresh, double highThresh,
                                                  int apertureSize, int L2gradient)
{ return cv4d::CudaCreate<OcvCudaCanny>([&]() { return CreateCannyImpl(lowThresh, highThresh,
                                                                      apertureSize, L2gradient); }); }
CV4D_API void __cdecl DestroyOcvCudaCanny(OcvCudaCanny* p) { if (p) p->DestroySelf(); }

static OcvCudaHoughLines* CreateHoughLinesImpl(float rho, float theta, int threshold,
                                               int doSort, int maxLines)
{
    CV4D_TRY
        cv::Ptr<cv::cuda::HoughLinesDetector> p =
            cv::cuda::createHoughLinesDetector(rho, theta, threshold, doSort != 0, maxLines);
        if (!p) return nullptr;
        OcvCudaHoughLines* w = new OcvCudaHoughLines();
        w->impl = p;
        return w;
    CV4D_CATCH
    return nullptr;
}
CV4D_API OcvCudaHoughLines* __cdecl CreateOcvCudaHoughLines(float rho, float theta, int threshold,
                                                            int doSort, int maxLines)
{ return cv4d::CudaCreate<OcvCudaHoughLines>([&]() { return CreateHoughLinesImpl(rho, theta, threshold,
                                                                                doSort, maxLines); }); }
CV4D_API void __cdecl DestroyOcvCudaHoughLines(OcvCudaHoughLines* p) { if (p) p->DestroySelf(); }

static OcvCudaHoughSegment* CreateHoughSegImpl(float rho, float theta, int minLineLength,
                                               int maxLineGap, int maxLines)
{
    CV4D_TRY
        cv::Ptr<cv::cuda::HoughSegmentDetector> p =
            cv::cuda::createHoughSegmentDetector(rho, theta, minLineLength, maxLineGap, maxLines);
        if (!p) return nullptr;
        OcvCudaHoughSegment* w = new OcvCudaHoughSegment();
        w->impl = p;
        return w;
    CV4D_CATCH
    return nullptr;
}
CV4D_API OcvCudaHoughSegment* __cdecl CreateOcvCudaHoughSegment(float rho, float theta,
                                                                int minLineLength, int maxLineGap, int maxLines)
{ return cv4d::CudaCreate<OcvCudaHoughSegment>([&]() { return CreateHoughSegImpl(rho, theta, minLineLength,
                                                                                maxLineGap, maxLines); }); }
CV4D_API void __cdecl DestroyOcvCudaHoughSegment(OcvCudaHoughSegment* p) { if (p) p->DestroySelf(); }

static OcvCudaHoughCircles* CreateHoughCirclesImpl(float dp, float minDist, int cannyThreshold,
                                                   int votesThreshold, int minRadius, int maxRadius)
{
    CV4D_TRY
        cv::Ptr<cv::cuda::HoughCirclesDetector> p =
            cv::cuda::createHoughCirclesDetector(dp, minDist, cannyThreshold, votesThreshold,
                                                 minRadius, maxRadius);
        if (!p) return nullptr;
        OcvCudaHoughCircles* w = new OcvCudaHoughCircles();
        w->impl = p;
        return w;
    CV4D_CATCH
    return nullptr;
}
CV4D_API OcvCudaHoughCircles* __cdecl CreateOcvCudaHoughCircles(float dp, float minDist,
        int cannyThreshold, int votesThreshold, int minRadius, int maxRadius)
{ return cv4d::CudaCreate<OcvCudaHoughCircles>([&]() { return CreateHoughCirclesImpl(dp, minDist,
        cannyThreshold, votesThreshold, minRadius, maxRadius); }); }
CV4D_API void __cdecl DestroyOcvCudaHoughCircles(OcvCudaHoughCircles* p) { if (p) p->DestroySelf(); }

static OcvCudaTemplateMatching* CreateTemplMatchImpl(int srcType, int method, int blockSize)
{
    CV4D_TRY
        cv::Ptr<cv::cuda::TemplateMatching> p = cv::cuda::createTemplateMatching(srcType, method,
            blockSize > 0 ? cv::Size(blockSize, blockSize) : cv::Size());
        if (!p) return nullptr;
        OcvCudaTemplateMatching* w = new OcvCudaTemplateMatching();
        w->impl = p;
        return w;
    CV4D_CATCH
    return nullptr;
}
CV4D_API OcvCudaTemplateMatching* __cdecl CreateOcvCudaTemplateMatching(int srcType, int method, int blockSize)
{ return cv4d::CudaCreate<OcvCudaTemplateMatching>([&]() { return CreateTemplMatchImpl(srcType, method, blockSize); }); }
CV4D_API void __cdecl DestroyOcvCudaTemplateMatching(OcvCudaTemplateMatching* p) { if (p) p->DestroySelf(); }

static OcvCudaGeneralizedHough* CreateGHoughImpl(int kind)
{
    CV4D_TRY
        OcvCudaGeneralizedHough* w = new OcvCudaGeneralizedHough();
        w->kind = kind;
        if (kind == 0) w->ballard = cv::cuda::createGeneralizedHoughBallard();
        else           w->guil    = cv::cuda::createGeneralizedHoughGuil();
        return w;
    CV4D_CATCH
    return nullptr;
}
CV4D_API OcvCudaGeneralizedHough* __cdecl CreateOcvCudaGeneralizedHough(int kind)
{ return cv4d::CudaCreate<OcvCudaGeneralizedHough>([&]() { return CreateGHoughImpl(kind); }); }
CV4D_API void __cdecl DestroyOcvCudaGeneralizedHough(OcvCudaGeneralizedHough* p) { if (p) p->DestroySelf(); }
