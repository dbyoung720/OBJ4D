//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_legacy.cpp   (模块: CUDA legacy 遗留算法)
//------------------------------------------------------------------------------
//  说明: cv::cuda::legacy 的包装：
//          ImagePyramid（图像金字塔，probe 已证必须传 GpuMat 输入）、
//          BackgroundSubtractorGMG / FGD（GPU 背景建模老算法）、
//          FastOpticalFlowBM（快速块匹配光流）及 3 个自由函数
//          （calcOpticalFlowBM / interpolateFrames / createOpticalFlowNeedleMap）。
//  Delphi 端各类的方法顺序必须与下面完全一致！
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudalegacy.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())

//==============================================================================
//  OcvCudaImagePyramid
//==============================================================================
class OcvCudaImagePyramid
{
public:
    cv::Ptr<cv::cuda::ImagePyramid> impl;
    void __cdecl DestroySelf() { delete this; }

    /// 取金字塔的一层，outRoi 为该层目标尺寸（可以为 (0,0) 保持原层尺寸）
    virtual void __cdecl GetLayer(OcvGpuMat* outImg, int outRoiW, int outRoiH)
    {
        CV4D_TRY if (impl && outImg)
            impl->getLayer(GM(outImg), cv::Size(outRoiW, outRoiH), cv::cuda::Stream::Null());
        CV4D_CATCH
    }
};

//==============================================================================
//  OcvCudaBGSubGMG
//==============================================================================
class OcvCudaBGSubGMG
{
public:
    cv::Ptr<cv::cuda::BackgroundSubtractorGMG> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Apply(OcvGpuMat* image, OcvGpuMat* fgmask, double learningRate)
    {
        CV4D_TRY if (impl && image && fgmask)
            impl->apply(GM(image), GM(fgmask), learningRate, cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual int    __cdecl GetMaxFeatures()          { CV4D_TRY return impl ? impl->getMaxFeatures() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMaxFeatures(int v)     { CV4D_TRY if (impl) impl->setMaxFeatures(v); CV4D_CATCH }
    virtual double __cdecl GetDefaultLearningRate()  { CV4D_TRY return impl ? impl->getDefaultLearningRate() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetDefaultLearningRate(double v) { CV4D_TRY if (impl) impl->setDefaultLearningRate(v); CV4D_CATCH }
    virtual int    __cdecl GetNumFrames()            { CV4D_TRY return impl ? impl->getNumFrames() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumFrames(int v)       { CV4D_TRY if (impl) impl->setNumFrames(v); CV4D_CATCH }
    virtual int    __cdecl GetQuantizationLevels()   { CV4D_TRY return impl ? impl->getQuantizationLevels() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetQuantizationLevels(int v) { CV4D_TRY if (impl) impl->setQuantizationLevels(v); CV4D_CATCH }
    virtual double __cdecl GetBackgroundPrior()      { CV4D_TRY return impl ? impl->getBackgroundPrior() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetBackgroundPrior(double v) { CV4D_TRY if (impl) impl->setBackgroundPrior(v); CV4D_CATCH }
    virtual int    __cdecl GetSmoothingRadius()      { CV4D_TRY return impl ? impl->getSmoothingRadius() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetSmoothingRadius(int v) { CV4D_TRY if (impl) impl->setSmoothingRadius(v); CV4D_CATCH }
    virtual double __cdecl GetDecisionThreshold()    { CV4D_TRY return impl ? impl->getDecisionThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetDecisionThreshold(double v) { CV4D_TRY if (impl) impl->setDecisionThreshold(v); CV4D_CATCH }
    virtual int    __cdecl GetUpdateBackgroundModel(){ CV4D_TRY return impl ? (impl->getUpdateBackgroundModel() ? 1 : 0) : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetUpdateBackgroundModel(int v) { CV4D_TRY if (impl) impl->setUpdateBackgroundModel(v != 0); CV4D_CATCH }
    virtual double __cdecl GetMinVal()               { CV4D_TRY return impl ? impl->getMinVal() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMinVal(double v)       { CV4D_TRY if (impl) impl->setMinVal(v); CV4D_CATCH }
    virtual double __cdecl GetMaxVal()               { CV4D_TRY return impl ? impl->getMaxVal() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMaxVal(double v)       { CV4D_TRY if (impl) impl->setMaxVal(v); CV4D_CATCH }
};

//==============================================================================
//  OcvCudaBGSubFGD
//==============================================================================
static void s_fgd_regions(cv::Ptr<cv::cuda::BackgroundSubtractorFGD>& f, OcvMatVector* out)
{
    std::vector<cv::Mat> regions;
    f->getForegroundRegions(regions);
    out->v.clear();
    for (size_t i = 0; i < regions.size(); ++i)
        out->v.push_back(new OcvMat(regions[i]));
}

class OcvCudaBGSubFGD
{
public:
    cv::Ptr<cv::cuda::BackgroundSubtractorFGD> impl;
    void __cdecl DestroySelf() { delete this; }

    // FGD 只继承基类 3 参 apply(image, fgmask, learningRate)，无 Stream 重载
    virtual void __cdecl Apply(OcvGpuMat* image, OcvGpuMat* fgmask, double learningRate)
    {
        CV4D_TRY if (impl && image && fgmask)
            impl->apply(GM(image), GM(fgmask), learningRate);
        CV4D_CATCH
    }

    /// 前景连通区域（CPU Mat 数组；容器接管所有权，Delphi 侧不要再单独销毁元素）
    virtual void __cdecl GetForegroundRegions(OcvMatVector* regions)
    {
        CV4D_TRY if (impl && regions) s_fgd_regions(impl, regions);
        CV4D_CATCH
    }
};

//==============================================================================
//  OcvCudaFastOFBM : FastOpticalFlowBM（operator() 包装成 Calc）
//==============================================================================
class OcvCudaFastOFBM
{
public:
    cv::cuda::FastOpticalFlowBM impl;
    void __cdecl DestroySelf() { delete this; }

    /// I0/I1 必须是 CV_32FC1；flowx/flowy 输出位移
    virtual void __cdecl Calc(OcvGpuMat* i0, OcvGpuMat* i1, OcvGpuMat* flowx, OcvGpuMat* flowy,
                              int searchWindow, int blockWindow)
    {
        CV4D_TRY if (i0 && i1 && flowx && flowy)
            impl(GM(i0), GM(i1), GM(flowx), GM(flowy), searchWindow, blockWindow,
                 cv::cuda::Stream::Null());
        CV4D_CATCH
    }
};

//==============================================================================
//  工厂导出
//==============================================================================
CV4D_API OcvCudaImagePyramid* __cdecl CreateOcvCudaImagePyramid(OcvGpuMat* img, int nLayers)
{
    return CudaCreate<OcvCudaImagePyramid>([&]() {
        CV4D_TRY { if (!img) return (OcvCudaImagePyramid*)nullptr;
                   OcvCudaImagePyramid* w = new OcvCudaImagePyramid();
                   w->impl = cv::cuda::createImagePyramid(GM(img), nLayers, cv::cuda::Stream::Null());
                   return w; } CV4D_CATCH return (OcvCudaImagePyramid*)nullptr;
    });
}

CV4D_API OcvCudaBGSubGMG* __cdecl CreateOcvCudaBGSubGMG(int initializationFrames, double decisionThreshold)
{
    return CudaCreate<OcvCudaBGSubGMG>([&]() {
        CV4D_TRY { OcvCudaBGSubGMG* w = new OcvCudaBGSubGMG();
                   w->impl = cv::cuda::createBackgroundSubtractorGMG(initializationFrames,
                             decisionThreshold);
                   return w; } CV4D_CATCH return (OcvCudaBGSubGMG*)nullptr;
    });
}

CV4D_API OcvCudaBGSubFGD* __cdecl CreateOcvCudaBGSubFGD()
{
    return CudaCreate<OcvCudaBGSubFGD>([&]() {
        CV4D_TRY { OcvCudaBGSubFGD* w = new OcvCudaBGSubFGD();
                   w->impl = cv::cuda::createBackgroundSubtractorFGD(); // 默认 FGDParams
                   return w; } CV4D_CATCH return (OcvCudaBGSubFGD*)nullptr;
    });
}

CV4D_API OcvCudaFastOFBM* __cdecl CreateOcvCudaFastOFBM()
{
    return CudaCreate<OcvCudaFastOFBM>([&]() {
        CV4D_TRY return new OcvCudaFastOFBM();
        CV4D_CATCH return (OcvCudaFastOFBM*)nullptr;
    });
}

//------------------------------------------------------------------------------
//  自由函数：块匹配光流 / 帧插值 / 光流方向图
//------------------------------------------------------------------------------
static void s_ofbm_impl(OcvGpuMat* prev, OcvGpuMat* curr, int blockW, int blockH,
                        int shiftW, int shiftH, int rangeW, int rangeH, int usePrevious,
                        OcvGpuMat* velx, OcvGpuMat* vely, OcvGpuMat* buf)
{
    cv::cuda::calcOpticalFlowBM(GM(prev), GM(curr),
        cv::Size(blockW, blockH), cv::Size(shiftW, shiftH), cv::Size(rangeW, rangeH),
        usePrevious != 0, GM(velx), GM(vely), GM(buf), cv::cuda::Stream::Null());
}
static void s_interp_impl(OcvGpuMat* f0, OcvGpuMat* f1, OcvGpuMat* fu, OcvGpuMat* fv,
                          OcvGpuMat* bu, OcvGpuMat* bv, float pos, OcvGpuMat* newFrame,
                          OcvGpuMat* buf)
{
    cv::cuda::interpolateFrames(GM(f0), GM(f1), GM(fu), GM(fv), GM(bu), GM(bv),
        pos, GM(newFrame), GM(buf), cv::cuda::Stream::Null());
}
static void s_needle_impl(OcvGpuMat* u, OcvGpuMat* v, OcvGpuMat* vertex, OcvGpuMat* colors)
{
    cv::cuda::createOpticalFlowNeedleMap(GM(u), GM(v), GM(vertex), GM(colors));
}

CV4D_API void __cdecl cv4d_CudaLegacyCalcOpticalFlowBM(OcvGpuMat* prev, OcvGpuMat* curr,
        int blockW, int blockH, int shiftW, int shiftH, int rangeW, int rangeH, int usePrevious,
        OcvGpuMat* velx, OcvGpuMat* vely, OcvGpuMat* buf)
{
    if (!CudaEnsure() || !prev || !curr || !velx || !vely || !buf) return;
    __try { s_ofbm_impl(prev, curr, blockW, blockH, shiftW, shiftH, rangeW, rangeH,
                        usePrevious, velx, vely, buf); }
    __except (EXCEPTION_EXECUTE_HANDLER) {}
}

CV4D_API void __cdecl cv4d_CudaLegacyInterpolateFrames(OcvGpuMat* f0, OcvGpuMat* f1,
        OcvGpuMat* fu, OcvGpuMat* fv, OcvGpuMat* bu, OcvGpuMat* bv, double pos,
        OcvGpuMat* newFrame, OcvGpuMat* buf)
{
    if (!CudaEnsure() || !f0 || !f1 || !fu || !fv || !bu || !bv || !newFrame || !buf) return;
    __try { s_interp_impl(f0, f1, fu, fv, bu, bv, (float)pos, newFrame, buf); }
    __except (EXCEPTION_EXECUTE_HANDLER) {}
}

CV4D_API void __cdecl cv4d_CudaLegacyNeedleMap(OcvGpuMat* u, OcvGpuMat* v,
                                               OcvGpuMat* vertex, OcvGpuMat* colors)
{
    if (!CudaEnsure() || !u || !v || !vertex || !colors) return;
    __try { s_needle_impl(u, v, vertex, colors); }
    __except (EXCEPTION_EXECUTE_HANDLER) {}
}

//------------------------------------------------------------------------------
//  销毁导出
//------------------------------------------------------------------------------
CV4D_API void __cdecl DestroyOcvCudaImagePyramid(OcvCudaImagePyramid* p) { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaBGSubGMG(OcvCudaBGSubGMG* p)         { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaBGSubFGD(OcvCudaBGSubFGD* p)         { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaFastOFBM(OcvCudaFastOFBM* p)         { if (p) p->DestroySelf(); }
