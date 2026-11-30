//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_objdetect.cpp   (模块: CUDA 目标检测)
//------------------------------------------------------------------------------
//  说明: cv::cuda::HOG（行人检测）与 cv::cuda::CascadeClassifier（HAAR/LBP
//        级联）的包装。检测结果走 CPU 容器（OcvPointVector/OcvRectVector/
//        OcvDoubleVector）；Cascade 的两步流程（detectMultiScale 出 GpuMat
//        objbuf -> convert 转 Rect）原样保留。
//  Delphi 端各类的方法顺序必须与下面完全一致！
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudaobjdetect.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())

//==============================================================================
//  OcvCudaHog
//==============================================================================
static void s_hog_detect(cv::Ptr<cv::cuda::HOG>& h, OcvGpuMat* img,
                         OcvPointVector* pts, OcvDoubleVector* conf)
{
    std::vector<cv::Point> vp;
    std::vector<double> vc;
    h->detect(GM(img), vp, &vc);
    pts->v.reserve(vp.size());
    for (size_t i = 0; i < vp.size(); ++i) pts->v.push_back(cv4d::From(vp[i]));
    conf->v.assign(vc.begin(), vc.end());
}

static void s_hog_detect_ms(cv::Ptr<cv::cuda::HOG>& h, OcvGpuMat* img,
                            OcvRectVector* rects, OcvDoubleVector* conf)
{
    std::vector<cv::Rect> vr;
    std::vector<double> vc;
    h->detectMultiScale(GM(img), vr, &vc);
    rects->v.reserve(vr.size());
    for (size_t i = 0; i < vr.size(); ++i) rects->v.push_back(cv4d::From(vr[i]));
    conf->v.assign(vc.begin(), vc.end());
}

class OcvCudaHog
{
public:
    cv::Ptr<cv::cuda::HOG> impl;
    void __cdecl DestroySelf() { delete this; }

    /// 单尺度检测（需先设好 winStride 等）：found/conf 同长
    virtual void __cdecl Detect(OcvGpuMat* img, OcvPointVector* found, OcvDoubleVector* confidences)
    {
        CV4D_TRY if (impl && img && found && confidences)
            s_hog_detect(impl, img, found, confidences);
        CV4D_CATCH
    }

    /// 多尺度检测：rects/conf 同长
    virtual void __cdecl DetectMultiScale(OcvGpuMat* img, OcvRectVector* found, OcvDoubleVector* confidences)
    {
        CV4D_TRY if (impl && img && found && confidences)
            s_hog_detect_ms(impl, img, found, confidences);
        CV4D_CATCH
    }

    /// 整图块描述子（2D 数组输出到 GpuMat）
    virtual void __cdecl Compute(OcvGpuMat* img, OcvGpuMat* descriptors)
    {
        CV4D_TRY if (impl && img && descriptors)
            impl->compute(GM(img), GM(descriptors), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    /// 装入默认行人 SVM 检测器
    virtual void __cdecl UseDefaultPeopleDetector()
    {
        CV4D_TRY if (impl) impl->setSVMDetector(impl->getDefaultPeopleDetector());
        CV4D_CATCH
    }

    virtual void __cdecl SetSVMDetector(OcvMat* detector)
    {
        CV4D_TRY if (impl && detector) impl->setSVMDetector(detector->Native());
        CV4D_CATCH
    }

    virtual double __cdecl GetWinSigma()       { CV4D_TRY return impl ? impl->getWinSigma() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetWinSigma(double v) { CV4D_TRY if (impl) impl->setWinSigma(v); CV4D_CATCH }
    virtual double __cdecl GetL2HysThreshold() { CV4D_TRY return impl ? impl->getL2HysThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetL2HysThreshold(double v) { CV4D_TRY if (impl) impl->setL2HysThreshold(v); CV4D_CATCH }
    virtual int    __cdecl GetGammaCorrection(){ CV4D_TRY return impl ? (impl->getGammaCorrection() ? 1 : 0) : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetGammaCorrection(int v) { CV4D_TRY if (impl) impl->setGammaCorrection(v != 0); CV4D_CATCH }
    virtual int    __cdecl GetNumLevels()      { CV4D_TRY return impl ? impl->getNumLevels() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumLevels(int v) { CV4D_TRY if (impl) impl->setNumLevels(v); CV4D_CATCH }
    virtual double __cdecl GetHitThreshold()   { CV4D_TRY return impl ? impl->getHitThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetHitThreshold(double v) { CV4D_TRY if (impl) impl->setHitThreshold(v); CV4D_CATCH }
    virtual int    __cdecl GetWinStrideW()     { CV4D_TRY return impl ? impl->getWinStride().width : 0; CV4D_CATCH return 0; }
    virtual int    __cdecl GetWinStrideH()     { CV4D_TRY return impl ? impl->getWinStride().height : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetWinStride(int w, int h) { CV4D_TRY if (impl) impl->setWinStride(cv::Size(w, h)); CV4D_CATCH }
    virtual double __cdecl GetScaleFactor()    { CV4D_TRY return impl ? impl->getScaleFactor() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetScaleFactor(double v) { CV4D_TRY if (impl) impl->setScaleFactor(v); CV4D_CATCH }
    virtual int    __cdecl GetGroupThreshold() { CV4D_TRY return impl ? impl->getGroupThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetGroupThreshold(int v) { CV4D_TRY if (impl) impl->setGroupThreshold(v); CV4D_CATCH }
    virtual int    __cdecl GetDescriptorSize()     { CV4D_TRY return impl ? (int)impl->getDescriptorSize() : 0; CV4D_CATCH return 0; }
    virtual int    __cdecl GetBlockHistogramSize() { CV4D_TRY return impl ? (int)impl->getBlockHistogramSize() : 0; CV4D_CATCH return 0; }
};

//==============================================================================
//  OcvCudaCascade
//==============================================================================
static void s_cascade_convert(cv::Ptr<cv::cuda::CascadeClassifier>& c,
                              OcvGpuMat* objbuf, OcvRectVector* rects)
{
    std::vector<cv::Rect> vr;
    c->convert(GM(objbuf), vr);
    rects->v.reserve(vr.size());
    for (size_t i = 0; i < vr.size(); ++i) rects->v.push_back(cv4d::From(vr[i]));
}

class OcvCudaCascade
{
public:
    cv::Ptr<cv::cuda::CascadeClassifier> impl;
    void __cdecl DestroySelf() { delete this; }

    /// 第一步：检测结果进 objbuf（内部表示 GpuMat）
    virtual void __cdecl DetectMultiScale(OcvGpuMat* image, OcvGpuMat* objbuf)
    {
        CV4D_TRY if (impl && image && objbuf)
            impl->detectMultiScale(GM(image), GM(objbuf), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    /// 第二步：objbuf -> CPU Rect 容器
    virtual void __cdecl Convert(OcvGpuMat* objbuf, OcvRectVector* objects)
    {
        CV4D_TRY if (impl && objbuf && objects)
            s_cascade_convert(impl, objbuf, objects);
        CV4D_CATCH
    }

    virtual void   __cdecl SetMaxObjectSize(int w, int h) { CV4D_TRY if (impl) impl->setMaxObjectSize(cv::Size(w, h)); CV4D_CATCH }
    virtual int    __cdecl GetMaxObjectSizeW() { CV4D_TRY return impl ? impl->getMaxObjectSize().width : 0; CV4D_CATCH return 0; }
    virtual int    __cdecl GetMaxObjectSizeH() { CV4D_TRY return impl ? impl->getMaxObjectSize().height : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMinObjectSize(int w, int h) { CV4D_TRY if (impl) impl->setMinObjectSize(cv::Size(w, h)); CV4D_CATCH }
    virtual int    __cdecl GetMinObjectSizeW() { CV4D_TRY return impl ? impl->getMinObjectSize().width : 0; CV4D_CATCH return 0; }
    virtual int    __cdecl GetMinObjectSizeH() { CV4D_TRY return impl ? impl->getMinObjectSize().height : 0; CV4D_CATCH return 0; }
    virtual double __cdecl GetScaleFactor()    { CV4D_TRY return impl ? impl->getScaleFactor() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetScaleFactor(double v) { CV4D_TRY if (impl) impl->setScaleFactor(v); CV4D_CATCH }
    virtual int    __cdecl GetMinNeighbors()   { CV4D_TRY return impl ? impl->getMinNeighbors() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMinNeighbors(int v) { CV4D_TRY if (impl) impl->setMinNeighbors(v); CV4D_CATCH }
    virtual int    __cdecl GetFindLargestObject() { CV4D_TRY return impl ? (impl->getFindLargestObject() ? 1 : 0) : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetFindLargestObject(int v) { CV4D_TRY if (impl) impl->setFindLargestObject(v != 0); CV4D_CATCH }
    virtual int    __cdecl GetMaxNumObjects()  { CV4D_TRY return impl ? impl->getMaxNumObjects() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMaxNumObjects(int v) { CV4D_TRY if (impl) impl->setMaxNumObjects(v); CV4D_CATCH }
    virtual int    __cdecl GetClassifierSizeW(){ CV4D_TRY return impl ? impl->getClassifierSize().width : 0; CV4D_CATCH return 0; }
    virtual int    __cdecl GetClassifierSizeH(){ CV4D_TRY return impl ? impl->getClassifierSize().height : 0; CV4D_CATCH return 0; }
};

//==============================================================================
//  工厂导出
//==============================================================================
CV4D_API OcvCudaHog* __cdecl CreateOcvCudaHog(int winW, int winH, int blockW, int blockH,
                                              int strideW, int strideH, int cellW, int cellH,
                                              int nbins)
{
    return CudaCreate<OcvCudaHog>([&]() {
        CV4D_TRY { OcvCudaHog* w = new OcvCudaHog();
                   w->impl = cv::cuda::HOG::create(cv::Size(winW, winH), cv::Size(blockW, blockH),
                             cv::Size(strideW, strideH), cv::Size(cellW, cellH), nbins);
                   return w; } CV4D_CATCH return (OcvCudaHog*)nullptr;
    });
}

CV4D_API OcvCudaCascade* __cdecl CreateOcvCudaCascade(const char* filename)
{
    return CudaCreate<OcvCudaCascade>([&]() {
        CV4D_TRY { if (!filename) return (OcvCudaCascade*)nullptr;
                   OcvCudaCascade* w = new OcvCudaCascade();
                   w->impl = cv::cuda::CascadeClassifier::create(std::string(filename));
                   return w; } CV4D_CATCH return (OcvCudaCascade*)nullptr;
    });
}

//------------------------------------------------------------------------------
//  销毁导出
//------------------------------------------------------------------------------
CV4D_API void __cdecl DestroyOcvCudaHog(OcvCudaHog* p)         { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaCascade(OcvCudaCascade* p) { if (p) p->DestroySelf(); }
