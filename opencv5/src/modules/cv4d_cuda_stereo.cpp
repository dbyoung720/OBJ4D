//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_stereo.cpp   (模块: CUDA 立体匹配)
//------------------------------------------------------------------------------
//  说明: cv::cuda 立体匹配家族的包装：
//          StereoBM / StereoBeliefPropagation / StereoConstantSpaceBP /
//          StereoSGM / DisparityBilateralFilter
//        类层次：cuda::StereoConstantSpaceBP 继承 cuda::StereoBeliefPropagation，
//        Delphi 侧为省事把两类声明成平行的独立类（CSBP 自带 BP 的全部方法），
//        各自的工厂返回各自类型，不共享 vtable —— 避免跨类槽位错配。
//  Delphi 端各类的方法顺序必须与下面完全一致！
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudastereo.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())

//==============================================================================
//  OcvCudaStereoBM
//==============================================================================
class OcvCudaStereoBM
{
public:
    cv::Ptr<cv::cuda::StereoBM> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Compute(OcvGpuMat* left, OcvGpuMat* right, OcvGpuMat* disparity)
    {
        CV4D_TRY if (impl && left && right && disparity)
            impl->compute(GM(left), GM(right), GM(disparity));
        CV4D_CATCH
    }

    virtual int  __cdecl GetNumDisparities() { CV4D_TRY return impl ? impl->getNumDisparities() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetNumDisparities(int v) { CV4D_TRY if (impl) impl->setNumDisparities(v); CV4D_CATCH }
    virtual int  __cdecl GetBlockSize()      { CV4D_TRY return impl ? impl->getBlockSize() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetBlockSize(int v) { CV4D_TRY if (impl) impl->setBlockSize(v); CV4D_CATCH }
};

//==============================================================================
//  OcvCudaStereoBP
//==============================================================================
class OcvCudaStereoBP
{
public:
    cv::Ptr<cv::cuda::StereoBeliefPropagation> impl;
    void __cdecl DestroySelf() { delete this; }

    /// 双图 -> 视差图
    virtual void __cdecl Compute(OcvGpuMat* left, OcvGpuMat* right, OcvGpuMat* disparity)
    {
        CV4D_TRY if (impl && left && right && disparity)
            impl->compute(GM(left), GM(right), GM(disparity));
        CV4D_CATCH
    }

    /// 用户自供数据代价：data 为 msg_type 类型、尺寸 (cols*ndisp, rows)
    virtual void __cdecl ComputeData(OcvGpuMat* data, OcvGpuMat* disparity)
    {
        CV4D_TRY if (impl && data && disparity)
            impl->compute(GM(data), GM(disparity), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual int    __cdecl GetNumIters()      { CV4D_TRY return impl ? impl->getNumIters() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumIters(int v) { CV4D_TRY if (impl) impl->setNumIters(v); CV4D_CATCH }
    virtual int    __cdecl GetNumLevels()     { CV4D_TRY return impl ? impl->getNumLevels() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumLevels(int v){ CV4D_TRY if (impl) impl->setNumLevels(v); CV4D_CATCH }
    virtual double __cdecl GetMaxDataTerm()   { CV4D_TRY return impl ? impl->getMaxDataTerm() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMaxDataTerm(double v) { CV4D_TRY if (impl) impl->setMaxDataTerm(v); CV4D_CATCH }
    virtual double __cdecl GetDataWeight()    { CV4D_TRY return impl ? impl->getDataWeight() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetDataWeight(double v)  { CV4D_TRY if (impl) impl->setDataWeight(v); CV4D_CATCH }
    virtual double __cdecl GetMaxDiscTerm()   { CV4D_TRY return impl ? impl->getMaxDiscTerm() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMaxDiscTerm(double v) { CV4D_TRY if (impl) impl->setMaxDiscTerm(v); CV4D_CATCH }
    virtual double __cdecl GetDiscSingleJump(){ CV4D_TRY return impl ? impl->getDiscSingleJump() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetDiscSingleJump(double v) { CV4D_TRY if (impl) impl->setDiscSingleJump(v); CV4D_CATCH }
    virtual int    __cdecl GetMsgType()       { CV4D_TRY return impl ? impl->getMsgType() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMsgType(int v)  { CV4D_TRY if (impl) impl->setMsgType(v); CV4D_CATCH }
};

//==============================================================================
//  OcvCudaStereoCSBP : ConstantSpaceBP（方法全集含 BP 部分的镜像）
//==============================================================================
class OcvCudaStereoCSBP
{
public:
    cv::Ptr<cv::cuda::StereoConstantSpaceBP> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Compute(OcvGpuMat* left, OcvGpuMat* right, OcvGpuMat* disparity)
    {
        CV4D_TRY if (impl && left && right && disparity)
            impl->compute(GM(left), GM(right), GM(disparity));
        CV4D_CATCH
    }

    virtual void __cdecl ComputeData(OcvGpuMat* data, OcvGpuMat* disparity)
    {
        CV4D_TRY if (impl && data && disparity)
            impl->compute(GM(data), GM(disparity), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual int    __cdecl GetNumIters()      { CV4D_TRY return impl ? impl->getNumIters() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumIters(int v) { CV4D_TRY if (impl) impl->setNumIters(v); CV4D_CATCH }
    virtual int    __cdecl GetNumLevels()     { CV4D_TRY return impl ? impl->getNumLevels() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumLevels(int v){ CV4D_TRY if (impl) impl->setNumLevels(v); CV4D_CATCH }
    virtual double __cdecl GetMaxDataTerm()   { CV4D_TRY return impl ? impl->getMaxDataTerm() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMaxDataTerm(double v) { CV4D_TRY if (impl) impl->setMaxDataTerm(v); CV4D_CATCH }
    virtual double __cdecl GetDataWeight()    { CV4D_TRY return impl ? impl->getDataWeight() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetDataWeight(double v)  { CV4D_TRY if (impl) impl->setDataWeight(v); CV4D_CATCH }
    virtual double __cdecl GetMaxDiscTerm()   { CV4D_TRY return impl ? impl->getMaxDiscTerm() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMaxDiscTerm(double v) { CV4D_TRY if (impl) impl->setMaxDiscTerm(v); CV4D_CATCH }
    virtual double __cdecl GetDiscSingleJump(){ CV4D_TRY return impl ? impl->getDiscSingleJump() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetDiscSingleJump(double v) { CV4D_TRY if (impl) impl->setDiscSingleJump(v); CV4D_CATCH }
    virtual int    __cdecl GetMsgType()       { CV4D_TRY return impl ? impl->getMsgType() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMsgType(int v)  { CV4D_TRY if (impl) impl->setMsgType(v); CV4D_CATCH }

    // ---- CSBP 专有 ----
    virtual int    __cdecl GetNrPlane()       { CV4D_TRY return impl ? impl->getNrPlane() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNrPlane(int v)  { CV4D_TRY if (impl) impl->setNrPlane(v); CV4D_CATCH }
    virtual int    __cdecl GetUseLocalInitDataCost()
    { CV4D_TRY return (impl && impl->getUseLocalInitDataCost()) ? 1 : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetUseLocalInitDataCost(int v)
    { CV4D_TRY if (impl) impl->setUseLocalInitDataCost(v != 0); CV4D_CATCH }
};

//==============================================================================
//  OcvCudaStereoSGM
//==============================================================================
class OcvCudaStereoSGM
{
public:
    cv::Ptr<cv::cuda::StereoSGM> impl;
    void __cdecl DestroySelf() { delete this; }

    /// 输出 16SC1 视差（4 个小数位）
    virtual void __cdecl Compute(OcvGpuMat* left, OcvGpuMat* right, OcvGpuMat* disparity)
    {
        CV4D_TRY if (impl && left && right && disparity)
            impl->compute(GM(left), GM(right), GM(disparity));
        CV4D_CATCH
    }
};

//==============================================================================
//  OcvCudaDispBilateralFilter : 视差图联合双边滤波细化
//==============================================================================
class OcvCudaDispBilateralFilter
{
public:
    cv::Ptr<cv::cuda::DisparityBilateralFilter> impl;
    void __cdecl DestroySelf() { delete this; }

    /// disparity: 8UC1/16SC1 视差；image: 8UC1/8UC3 灰度或彩色引导图
    virtual void __cdecl Apply(OcvGpuMat* disparity, OcvGpuMat* image, OcvGpuMat* dst)
    {
        CV4D_TRY if (impl && disparity && image && dst)
            impl->apply(GM(disparity), GM(image), GM(dst), cv::cuda::Stream::Null());
        CV4D_CATCH
    }

    virtual int    __cdecl GetNumDisparities()      { CV4D_TRY return impl ? impl->getNumDisparities() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumDisparities(int v) { CV4D_TRY if (impl) impl->setNumDisparities(v); CV4D_CATCH }
    virtual int    __cdecl GetRadius()              { CV4D_TRY return impl ? impl->getRadius() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetRadius(int v)         { CV4D_TRY if (impl) impl->setRadius(v); CV4D_CATCH }
    virtual int    __cdecl GetNumIters()            { CV4D_TRY return impl ? impl->getNumIters() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNumIters(int v)       { CV4D_TRY if (impl) impl->setNumIters(v); CV4D_CATCH }
    virtual double __cdecl GetEdgeThreshold()       { CV4D_TRY return impl ? impl->getEdgeThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetEdgeThreshold(double v) { CV4D_TRY if (impl) impl->setEdgeThreshold(v); CV4D_CATCH }
    virtual double __cdecl GetMaxDiscThreshold()    { CV4D_TRY return impl ? impl->getMaxDiscThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetMaxDiscThreshold(double v) { CV4D_TRY if (impl) impl->setMaxDiscThreshold(v); CV4D_CATCH }
    virtual double __cdecl GetSigmaRange()          { CV4D_TRY return impl ? impl->getSigmaRange() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetSigmaRange(double v)  { CV4D_TRY if (impl) impl->setSigmaRange(v); CV4D_CATCH }
};

//==============================================================================
//  工厂导出
//==============================================================================
CV4D_API OcvCudaStereoBM* __cdecl CreateOcvCudaStereoBM(int numDisparities, int blockSize)
{
    return CudaCreate<OcvCudaStereoBM>([&]() {
        CV4D_TRY { OcvCudaStereoBM* w = new OcvCudaStereoBM();
                   w->impl = cv::cuda::createStereoBM(numDisparities, blockSize);
                   return w; } CV4D_CATCH return (OcvCudaStereoBM*)nullptr;
    });
}

CV4D_API OcvCudaStereoBP* __cdecl CreateOcvCudaStereoBP(int ndisp, int iters, int levels, int msgType)
{
    return CudaCreate<OcvCudaStereoBP>([&]() {
        CV4D_TRY { OcvCudaStereoBP* w = new OcvCudaStereoBP();
                   w->impl = cv::cuda::createStereoBeliefPropagation(ndisp, iters, levels, msgType);
                   return w; } CV4D_CATCH return (OcvCudaStereoBP*)nullptr;
    });
}

CV4D_API OcvCudaStereoCSBP* __cdecl CreateOcvCudaStereoCSBP(int ndisp, int iters, int levels,
                                                            int nrPlane, int msgType)
{
    return CudaCreate<OcvCudaStereoCSBP>([&]() {
        CV4D_TRY { OcvCudaStereoCSBP* w = new OcvCudaStereoCSBP();
                   w->impl = cv::cuda::createStereoConstantSpaceBP(ndisp, iters, levels, nrPlane, msgType);
                   return w; } CV4D_CATCH return (OcvCudaStereoCSBP*)nullptr;
    });
}

CV4D_API OcvCudaStereoSGM* __cdecl CreateOcvCudaStereoSGM(int minDisparity, int numDisparities,
                                                          int P1, int P2, int uniquenessRatio, int mode)
{
    return CudaCreate<OcvCudaStereoSGM>([&]() {
        CV4D_TRY { OcvCudaStereoSGM* w = new OcvCudaStereoSGM();
                   w->impl = cv::cuda::createStereoSGM(minDisparity, numDisparities, P1, P2,
                                                       uniquenessRatio, mode);
                   return w; } CV4D_CATCH return (OcvCudaStereoSGM*)nullptr;
    });
}

CV4D_API OcvCudaDispBilateralFilter* __cdecl CreateOcvCudaDispBilateralFilter(int ndisp, int radius, int iters)
{
    return CudaCreate<OcvCudaDispBilateralFilter>([&]() {
        CV4D_TRY { OcvCudaDispBilateralFilter* w = new OcvCudaDispBilateralFilter();
                   w->impl = cv::cuda::createDisparityBilateralFilter(ndisp, radius, iters);
                   return w; } CV4D_CATCH return (OcvCudaDispBilateralFilter*)nullptr;
    });
}

//------------------------------------------------------------------------------
//  estimateRecommendedParams（静态方法，无对象；也要过 CudaEnsure 门）
//------------------------------------------------------------------------------
CV4D_API void __cdecl cv4d_CudaStereoEstimateParamsBP(int width, int height,
                                                      int* ndisp, int* iters, int* levels)
{
    if (!ndisp || !iters || !levels || !CudaEnsure()) return;
    __try {
        int n = 0, i = 0, l = 0;
        cv::cuda::StereoBeliefPropagation::estimateRecommendedParams(width, height, n, i, l);
        *ndisp = n; *iters = i; *levels = l;
    }
    __except (EXCEPTION_EXECUTE_HANDLER) {}
}

CV4D_API void __cdecl cv4d_CudaStereoEstimateParamsCSBP(int width, int height,
                                                        int* ndisp, int* iters, int* levels, int* nrPlane)
{
    if (!ndisp || !iters || !levels || !nrPlane || !CudaEnsure()) return;
    __try {
        int n = 0, i = 0, l = 0, p = 0;
        cv::cuda::StereoConstantSpaceBP::estimateRecommendedParams(width, height, n, i, l, p);
        *ndisp = n; *iters = i; *levels = l; *nrPlane = p;
    }
    __except (EXCEPTION_EXECUTE_HANDLER) {}
}

//------------------------------------------------------------------------------
//  工具函数：视差 -> 3D 重投影 / 视差图上色
//  （实现放独立函数：Stream 临时对象不能与 __try 同函数共存，C2712）
//------------------------------------------------------------------------------
static void s_reproject_impl(OcvGpuMat* disp, OcvMat* Q, int dstCn, OcvGpuMat* xyzw)
{
    cv::cuda::reprojectImageTo3D(GM(disp), GM(xyzw), Q->Native(), dstCn, cv::cuda::Stream::Null());
}
static void s_drawdisp_impl(OcvGpuMat* disp, OcvGpuMat* dst, int ndisp)
{
    cv::cuda::drawColorDisp(GM(disp), GM(dst), ndisp, cv::cuda::Stream::Null());
}

CV4D_API void __cdecl cv4d_CudaStereoReprojectTo3D(OcvGpuMat* disp, OcvMat* Q, int dstCn, OcvGpuMat* xyzw)
{
    if (!CudaEnsure() || !disp || !Q || !xyzw) return;
    __try { s_reproject_impl(disp, Q, dstCn, xyzw); }
    __except (EXCEPTION_EXECUTE_HANDLER) {}
}

CV4D_API void __cdecl cv4d_CudaStereoDrawColorDisp(OcvGpuMat* disp, OcvGpuMat* dst, int ndisp)
{
    if (!CudaEnsure() || !disp || !dst) return;
    __try { s_drawdisp_impl(disp, dst, ndisp); }
    __except (EXCEPTION_EXECUTE_HANDLER) {}
}

//------------------------------------------------------------------------------
//  销毁导出
//------------------------------------------------------------------------------
CV4D_API void __cdecl DestroyOcvCudaStereoBM(OcvCudaStereoBM* p)          { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaStereoBP(OcvCudaStereoBP* p)          { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaStereoCSBP(OcvCudaStereoCSBP* p)      { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaStereoSGM(OcvCudaStereoSGM* p)        { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaDispBilateralFilter(OcvCudaDispBilateralFilter* p) { if (p) p->DestroySelf(); }
