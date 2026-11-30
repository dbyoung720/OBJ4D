//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_optflow.cpp   (模块: CUDA 光流)
//------------------------------------------------------------------------------
//  说明: cv::cuda 光流家族的包装：
//          Brox / SparsePyrLK / DensePyrLK / Farneback / Dual_TVL1 /
//          NvidiaHWOpticalFlow(2_0, Turing 及以上硬件光流)
//        稀疏光流的点集走 OcvPoint2fVector，status/err 走 OcvByteVector/
//        OcvFloatVector（都是 CPU 侧容器）；图像一律 GpuMat。
//        Nvidia HW 需要显卡驱动带 nvofapi64.dll，缺失时工厂返回 nullptr。
//  Delphi 端各类的方法顺序必须与下面完全一致！
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudaoptflow.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())

//==============================================================================
//  OcvCudaBroxOpticalFlow（稠密）
//==============================================================================
class OcvCudaBroxOpticalFlow
{
public:
    cv::Ptr<cv::cuda::BroxOpticalFlow> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Calc(OcvGpuMat* i0, OcvGpuMat* i1, OcvGpuMat* flow)
    {
        CV4D_TRY if (impl && i0 && i1 && flow)
            impl->calc(GM(i0), GM(i1), GM(flow), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual double __cdecl GetFlowSmoothness() { CV4D_TRY return impl ? impl->getFlowSmoothness() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetFlowSmoothness(double v) { CV4D_TRY if (impl) impl->setFlowSmoothness(v); CV4D_CATCH }
    virtual double __cdecl GetGradientConstancyImportance() { CV4D_TRY return impl ? impl->getGradientConstancyImportance() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetGradientConstancyImportance(double v) { CV4D_TRY if (impl) impl->setGradientConstancyImportance(v); CV4D_CATCH }
    virtual double __cdecl GetPyramidScaleFactor() { CV4D_TRY return impl ? impl->getPyramidScaleFactor() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetPyramidScaleFactor(double v) { CV4D_TRY if (impl) impl->setPyramidScaleFactor(v); CV4D_CATCH }
    virtual int    __cdecl GetInnerIterations() { CV4D_TRY return impl ? impl->getInnerIterations() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetInnerIterations(int v) { CV4D_TRY if (impl) impl->setInnerIterations(v); CV4D_CATCH }
    virtual int    __cdecl GetOuterIterations() { CV4D_TRY return impl ? impl->getOuterIterations() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetOuterIterations(int v) { CV4D_TRY if (impl) impl->setOuterIterations(v); CV4D_CATCH }
    virtual int    __cdecl GetSolverIterations() { CV4D_TRY return impl ? impl->getSolverIterations() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetSolverIterations(int v) { CV4D_TRY if (impl) impl->setSolverIterations(v); CV4D_CATCH }
};

//==============================================================================
//  稀疏 LK：Calc(prevImg, nextImg, prevPts, nextPts, status, err)
//  （CUDA 实现要求点/状态/误差都是 GpuMat：
//    prevPts/nextPts 为 1xN CV_32FC2，status 为 1xN CV_8UC1，err 为 1xN CV_32FC1）
//==============================================================================
static void s_sparse_calc(cv::Ptr<cv::cuda::SparsePyrLKOpticalFlow>& f,
                          OcvGpuMat* prev, OcvGpuMat* next,
                          OcvGpuMat* prevPts, OcvGpuMat* nextPts,
                          OcvGpuMat* status, OcvGpuMat* err)
{
    if (nextPts) nextPts->Native().release();
    if (status) status->Native().release();
    if (err) err->Native().release();
    cv::cuda::GpuMat e = err ? GM(err) : cv::cuda::GpuMat();
    f->calc(GM(prev), GM(next), GM(prevPts), GM(nextPts), GM(status), e,
            cv::cuda::Stream::Null());
}

class OcvCudaSparsePyrLK
{
public:
    cv::Ptr<cv::cuda::SparsePyrLKOpticalFlow> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Calc(OcvGpuMat* prevImg, OcvGpuMat* nextImg,
                              OcvGpuMat* prevPts, OcvGpuMat* nextPts,
                              OcvGpuMat* status, OcvGpuMat* err)
    {
        CV4D_TRY if (impl && prevImg && nextImg && prevPts && nextPts && status)
            s_sparse_calc(impl, prevImg, nextImg, prevPts, nextPts, status, err);
        CV4D_CATCH
    }

    virtual int __cdecl GetWinSizeW()  { CV4D_TRY return impl ? impl->getWinSize().width : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetWinSizeH()  { CV4D_TRY return impl ? impl->getWinSize().height : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetMaxLevel()  { CV4D_TRY return impl ? impl->getMaxLevel() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetMaxLevel(int v) { CV4D_TRY if (impl) impl->setMaxLevel(v); CV4D_CATCH }
    virtual int __cdecl GetNumIters()  { CV4D_TRY return impl ? impl->getNumIters() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetNumIters(int v) { CV4D_TRY if (impl) impl->setNumIters(v); CV4D_CATCH }
    virtual int __cdecl GetUseInitialFlow() { CV4D_TRY return (impl && impl->getUseInitialFlow()) ? 1 : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetUseInitialFlow(int v) { CV4D_TRY if (impl) impl->setUseInitialFlow(v != 0); CV4D_CATCH }
};

//==============================================================================
//  稠密 LK
//==============================================================================
class OcvCudaDensePyrLK
{
public:
    cv::Ptr<cv::cuda::DensePyrLKOpticalFlow> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Calc(OcvGpuMat* i0, OcvGpuMat* i1, OcvGpuMat* flow)
    {
        CV4D_TRY if (impl && i0 && i1 && flow)
            impl->calc(GM(i0), GM(i1), GM(flow), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual int __cdecl GetWinSizeW()  { CV4D_TRY return impl ? impl->getWinSize().width : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetWinSizeH()  { CV4D_TRY return impl ? impl->getWinSize().height : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetMaxLevel()  { CV4D_TRY return impl ? impl->getMaxLevel() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetMaxLevel(int v) { CV4D_TRY if (impl) impl->setMaxLevel(v); CV4D_CATCH }
    virtual int __cdecl GetNumIters()  { CV4D_TRY return impl ? impl->getNumIters() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetNumIters(int v) { CV4D_TRY if (impl) impl->setNumIters(v); CV4D_CATCH }
    virtual int __cdecl GetUseInitialFlow() { CV4D_TRY return (impl && impl->getUseInitialFlow()) ? 1 : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetUseInitialFlow(int v) { CV4D_TRY if (impl) impl->setUseInitialFlow(v != 0); CV4D_CATCH }
};

//==============================================================================
//  Farneback
//==============================================================================
class OcvCudaFarneback
{
public:
    cv::Ptr<cv::cuda::FarnebackOpticalFlow> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Calc(OcvGpuMat* i0, OcvGpuMat* i1, OcvGpuMat* flow)
    {
        CV4D_TRY if (impl && i0 && i1 && flow)
            impl->calc(GM(i0), GM(i1), GM(flow), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual int    __cdecl GetNumLevels() { CV4D_TRY return impl ? impl->getNumLevels() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumLevels(int v) { CV4D_TRY if (impl) impl->setNumLevels(v); CV4D_CATCH }
    virtual double __cdecl GetPyrScale()  { CV4D_TRY return impl ? impl->getPyrScale() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetPyrScale(double v) { CV4D_TRY if (impl) impl->setPyrScale(v); CV4D_CATCH }
    virtual int    __cdecl GetFastPyramids() { CV4D_TRY return (impl && impl->getFastPyramids()) ? 1 : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetFastPyramids(int v) { CV4D_TRY if (impl) impl->setFastPyramids(v != 0); CV4D_CATCH }
    virtual int    __cdecl GetWinSize()   { CV4D_TRY return impl ? impl->getWinSize() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetWinSize(int v) { CV4D_TRY if (impl) impl->setWinSize(v); CV4D_CATCH }
    virtual int    __cdecl GetNumIters()  { CV4D_TRY return impl ? impl->getNumIters() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumIters(int v) { CV4D_TRY if (impl) impl->setNumIters(v); CV4D_CATCH }
    virtual int    __cdecl GetPolyN()     { CV4D_TRY return impl ? impl->getPolyN() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetPolyN(int v) { CV4D_TRY if (impl) impl->setPolyN(v); CV4D_CATCH }
    virtual double __cdecl GetPolySigma() { CV4D_TRY return impl ? impl->getPolySigma() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetPolySigma(double v) { CV4D_TRY if (impl) impl->setPolySigma(v); CV4D_CATCH }
    virtual int    __cdecl GetFlags()     { CV4D_TRY return impl ? impl->getFlags() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetFlags(int v) { CV4D_TRY if (impl) impl->setFlags(v); CV4D_CATCH }
};

//==============================================================================
//  Dual TVL1
//==============================================================================
class OcvCudaDualTVL1
{
public:
    cv::Ptr<cv::cuda::OpticalFlowDual_TVL1> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Calc(OcvGpuMat* i0, OcvGpuMat* i1, OcvGpuMat* flow)
    {
        CV4D_TRY if (impl && i0 && i1 && flow)
            impl->calc(GM(i0), GM(i1), GM(flow), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual double __cdecl GetTau()      { CV4D_TRY return impl ? impl->getTau() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetTau(double v) { CV4D_TRY if (impl) impl->setTau(v); CV4D_CATCH }
    virtual double __cdecl GetLambda()   { CV4D_TRY return impl ? impl->getLambda() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetLambda(double v) { CV4D_TRY if (impl) impl->setLambda(v); CV4D_CATCH }
    virtual double __cdecl GetGamma()    { CV4D_TRY return impl ? impl->getGamma() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetGamma(double v) { CV4D_TRY if (impl) impl->setGamma(v); CV4D_CATCH }
    virtual double __cdecl GetTheta()    { CV4D_TRY return impl ? impl->getTheta() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetTheta(double v) { CV4D_TRY if (impl) impl->setTheta(v); CV4D_CATCH }
    virtual int    __cdecl GetNumScales() { CV4D_TRY return impl ? impl->getNumScales() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumScales(int v) { CV4D_TRY if (impl) impl->setNumScales(v); CV4D_CATCH }
    virtual int    __cdecl GetNumWarps()  { CV4D_TRY return impl ? impl->getNumWarps() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumWarps(int v) { CV4D_TRY if (impl) impl->setNumWarps(v); CV4D_CATCH }
    virtual double __cdecl GetEpsilon()  { CV4D_TRY return impl ? impl->getEpsilon() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetEpsilon(double v) { CV4D_TRY if (impl) impl->setEpsilon(v); CV4D_CATCH }
    virtual int    __cdecl GetNumIterations() { CV4D_TRY return impl ? impl->getNumIterations() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumIterations(int v) { CV4D_TRY if (impl) impl->setNumIterations(v); CV4D_CATCH }
    virtual double __cdecl GetScaleStep() { CV4D_TRY return impl ? impl->getScaleStep() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetScaleStep(double v) { CV4D_TRY if (impl) impl->setScaleStep(v); CV4D_CATCH }
    virtual int    __cdecl GetUseInitialFlow() { CV4D_TRY return (impl && impl->getUseInitialFlow()) ? 1 : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetUseInitialFlow(int v) { CV4D_TRY if (impl) impl->setUseInitialFlow(v != 0); CV4D_CATCH }
};

//==============================================================================
//  NVIDIA 硬件光流（Turing 及以上；需要驱动侧 nvofapi64.dll）
//  输出 CV_16SC2 块向量（S10.5 定点），块数 = W*H / gridSize；
//  ConvertToFloat 把块向量转 CV_32FC2 浮点稠密向量。
//==============================================================================
class OcvCudaNvidiaOF
{
public:
    cv::Ptr<cv::cuda::NvidiaOpticalFlow_2_0> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Calc(OcvGpuMat* input, OcvGpuMat* reference, OcvGpuMat* flow)
    {
        CV4D_TRY if (impl && input && reference && flow)
            impl->calc(GM(input), GM(reference), GM(flow), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual void __cdecl ConvertToFloat(OcvGpuMat* flow, OcvGpuMat* floatFlow)
    {
        CV4D_TRY if (impl && flow && floatFlow)
            impl->convertToFloat(GM(flow), GM(floatFlow));
        CV4D_CATCH
    }

    virtual void __cdecl CollectGarbage()
    { CV4D_TRY if (impl) impl->collectGarbage(); CV4D_CATCH }

    virtual int __cdecl GetGridSize() { CV4D_TRY return impl ? impl->getGridSize() : 0; CV4D_CATCH return 0; }
};

//==============================================================================
//  工厂导出
//==============================================================================
CV4D_API OcvCudaBroxOpticalFlow* __cdecl CreateOcvCudaBroxOpticalFlow(double alpha, double gamma,
        double scaleFactor, int innerIterations, int outerIterations, int solverIterations)
{
    return CudaCreate<OcvCudaBroxOpticalFlow>([&]() {
        CV4D_TRY { OcvCudaBroxOpticalFlow* w = new OcvCudaBroxOpticalFlow();
                   w->impl = cv::cuda::BroxOpticalFlow::create(alpha, gamma, scaleFactor,
                             innerIterations, outerIterations, solverIterations);
                   return w; } CV4D_CATCH return (OcvCudaBroxOpticalFlow*)nullptr;
    });
}

CV4D_API OcvCudaSparsePyrLK* __cdecl CreateOcvCudaSparsePyrLK(int winW, int winH,
                                                              int maxLevel, int iters, int useInitialFlow)
{
    return CudaCreate<OcvCudaSparsePyrLK>([&]() {
        CV4D_TRY { OcvCudaSparsePyrLK* w = new OcvCudaSparsePyrLK();
                   w->impl = cv::cuda::SparsePyrLKOpticalFlow::create(cv::Size(winW, winH),
                             maxLevel, iters, useInitialFlow != 0);
                   return w; } CV4D_CATCH return (OcvCudaSparsePyrLK*)nullptr;
    });
}

CV4D_API OcvCudaDensePyrLK* __cdecl CreateOcvCudaDensePyrLK(int winW, int winH,
                                                            int maxLevel, int iters, int useInitialFlow)
{
    return CudaCreate<OcvCudaDensePyrLK>([&]() {
        CV4D_TRY { OcvCudaDensePyrLK* w = new OcvCudaDensePyrLK();
                   w->impl = cv::cuda::DensePyrLKOpticalFlow::create(cv::Size(winW, winH),
                             maxLevel, iters, useInitialFlow != 0);
                   return w; } CV4D_CATCH return (OcvCudaDensePyrLK*)nullptr;
    });
}

CV4D_API OcvCudaFarneback* __cdecl CreateOcvCudaFarneback(int numLevels, double pyrScale,
        int fastPyramids, int winSize, int numIters, int polyN, double polySigma, int flags)
{
    return CudaCreate<OcvCudaFarneback>([&]() {
        CV4D_TRY { OcvCudaFarneback* w = new OcvCudaFarneback();
                   w->impl = cv::cuda::FarnebackOpticalFlow::create(numLevels, pyrScale,
                             fastPyramids != 0, winSize, numIters, polyN, polySigma, flags);
                   return w; } CV4D_CATCH return (OcvCudaFarneback*)nullptr;
    });
}

CV4D_API OcvCudaDualTVL1* __cdecl CreateOcvCudaDualTVL1(double tau, double lambda, double theta,
        int nscales, int warps, double epsilon, int iterations, double scaleStep,
        double gamma, int useInitialFlow)
{
    return CudaCreate<OcvCudaDualTVL1>([&]() {
        CV4D_TRY { OcvCudaDualTVL1* w = new OcvCudaDualTVL1();
                   w->impl = cv::cuda::OpticalFlowDual_TVL1::create(tau, lambda, theta, nscales,
                             warps, epsilon, iterations, scaleStep, gamma, useInitialFlow != 0);
                   return w; } CV4D_CATCH return (OcvCudaDualTVL1*)nullptr;
    });
}

CV4D_API OcvCudaNvidiaOF* __cdecl CreateOcvCudaNvidiaOF(int width, int height, int perfPreset,
        int outputGridSize, int hintGridSize, int temporalHints, int externalHints,
        int costBuffer, int gpuId)
{
    return CudaCreate<OcvCudaNvidiaOF>([&]() {
        CV4D_TRY { OcvCudaNvidiaOF* w = new OcvCudaNvidiaOF();
                   w->impl = cv::cuda::NvidiaOpticalFlow_2_0::create(cv::Size(width, height),
                             (cv::cuda::NvidiaOpticalFlow_2_0::NVIDIA_OF_PERF_LEVEL)perfPreset,
                             (cv::cuda::NvidiaOpticalFlow_2_0::NVIDIA_OF_OUTPUT_VECTOR_GRID_SIZE)outputGridSize,
                             (cv::cuda::NvidiaOpticalFlow_2_0::NVIDIA_OF_HINT_VECTOR_GRID_SIZE)hintGridSize,
                             temporalHints != 0, externalHints != 0, costBuffer != 0, gpuId);
                   return w; } CV4D_CATCH return (OcvCudaNvidiaOF*)nullptr;
    });
}

//------------------------------------------------------------------------------
//  销毁导出
//------------------------------------------------------------------------------
CV4D_API void __cdecl DestroyOcvCudaBroxOpticalFlow(OcvCudaBroxOpticalFlow* p) { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaSparsePyrLK(OcvCudaSparsePyrLK* p)         { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaDensePyrLK(OcvCudaDensePyrLK* p)           { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaFarneback(OcvCudaFarneback* p)             { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaDualTVL1(OcvCudaDualTVL1* p)               { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaNvidiaOF(OcvCudaNvidiaOF* p)               { if (p) p->DestroySelf(); }
