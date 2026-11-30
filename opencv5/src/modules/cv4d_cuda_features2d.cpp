//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_cuda_features2d.cpp   (模块: CUDA 特征检测与匹配)
//------------------------------------------------------------------------------
//  说明: cv::cuda::features2d 家族的包装：
//          CornernessCriteria(Harris/MinEigenVal)、GoodFeaturesToTrack、
//          DescriptorMatcher(BF)、FastFeatureDetector、ORB。
//        稀疏点/关键点/匹配结果走 CPU 容器（OcvPoint2fVector/OcvKeyPointVector/
//        OcvDMatchVector）；KNN/Radius 匹配结果拍平进 OcvDMatchVector，
//        每个查询描述子的个数记录在 OcvIntVector（与 matches 同长）。
//  Delphi 端各类的方法顺序必须与下面完全一致！
//==============================================================================
#include "../common/ocv_cuda.h"
#include <opencv2/cudafeatures2d.hpp>

using namespace cv4d;

#define GM(p) ((p)->Native())

//==============================================================================
//  OcvCudaCornerness : Harris / MinEigenVal 角点响应
//==============================================================================
class OcvCudaCornerness
{
public:
    cv::Ptr<cv::cuda::CornernessCriteria> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Compute(OcvGpuMat* src, OcvGpuMat* dst)
    {
        CV4D_TRY if (impl && src && dst)
            impl->compute(GM(src), GM(dst), cv::cuda::Stream::Null());
        CV4D_CATCH
    }
};

//==============================================================================
//  OcvCudaGoodFeatures : GoodFeaturesToTrack 角点检测
//  corners 输出为 GpuMat（1 行 CV_32FC2，x/y 交错）
//==============================================================================
class OcvCudaGoodFeatures
{
public:
    cv::Ptr<cv::cuda::CornersDetector> impl;
    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Detect(OcvGpuMat* image, OcvGpuMat* corners, OcvGpuMat* mask)
    {
        CV4D_TRY if (impl && image && corners)
        {
            cv::cuda::GpuMat m = mask ? GM(mask) : cv::cuda::GpuMat();
            impl->detect(GM(image), GM(corners), m, cv::cuda::Stream::Null());
        }
        CV4D_CATCH
    }

    virtual void __cdecl SetMaxCorners(int v) { CV4D_TRY if (impl) impl->setMaxCorners(v); CV4D_CATCH }
    virtual void __cdecl SetMinDistance(double v) { CV4D_TRY if (impl) impl->setMinDistance(v); CV4D_CATCH }
};

//==============================================================================
//  OcvCudaDescriptorMatcher : BF 匹配（GpuMat 描述子进，DMatch 容器出）
//==============================================================================
static void s_match_impl(cv::Ptr<cv::cuda::DescriptorMatcher>& m, OcvGpuMat* query,
                         OcvGpuMat* train, OcvDMatchVector* out)
{
    std::vector<cv::DMatch> v;
    m->match(GM(query), GM(train), v);
    out->v.reserve(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        out->v.push_back(cv4d::From(v[i]));
}

static void s_multi_match_impl(cv::Ptr<cv::cuda::DescriptorMatcher>& m, OcvGpuMat* query,
                               OcvGpuMat* train, OcvDMatchVector* out, OcvIntVector* counts,
                               int mode /*0=knn,1=radius*/, double param)
{
    std::vector<std::vector<cv::DMatch>> vv;
    if (mode == 0) m->knnMatch(GM(query), GM(train), vv, (int)param);
    else           m->radiusMatch(GM(query), GM(train), vv, (float)param);
    for (size_t i = 0; i < vv.size(); ++i)
    {
        counts->v.push_back((int)vv[i].size());
        for (size_t j = 0; j < vv[i].size(); ++j)
            out->v.push_back(cv4d::From(vv[i][j]));
    }
}

class OcvCudaDescriptorMatcher
{
public:
    cv::Ptr<cv::cuda::DescriptorMatcher> impl;
    void __cdecl DestroySelf() { delete this; }

    /// 1 对 1 最近邻匹配
    virtual void __cdecl Match(OcvGpuMat* query, OcvGpuMat* train, OcvDMatchVector* matches)
    {
        CV4D_TRY if (impl && query && train && matches)
            s_match_impl(impl, query, train, matches);
        CV4D_CATCH
    }

    /// KNN / 半径匹配：结果拍平进 matches，counts 记录每查询项个数
    virtual void __cdecl KnnMatch(OcvGpuMat* query, OcvGpuMat* train, int k,
                                  OcvDMatchVector* matches, OcvIntVector* counts)
    {
        CV4D_TRY if (impl && query && train && matches && counts)
            s_multi_match_impl(impl, query, train, matches, counts, 0, k);
        CV4D_CATCH
    }

    virtual void __cdecl RadiusMatch(OcvGpuMat* query, OcvGpuMat* train, double maxDistance,
                                     OcvDMatchVector* matches, OcvIntVector* counts)
    {
        CV4D_TRY if (impl && query && train && matches && counts)
            s_multi_match_impl(impl, query, train, matches, counts, 1, maxDistance);
        CV4D_CATCH
    }

    /// 把训练描述子集合加入匹配器（之后的 MatchSingle 用单参重载，此处从简只留集合模式）
    virtual void __cdecl AddTrain(OcvGpuMatVector* descriptors)
    {
        CV4D_TRY if (impl && descriptors)
        {
            std::vector<cv::cuda::GpuMat> v;
            for (size_t i = 0; i < descriptors->v.size(); ++i)
                if (descriptors->v[i]) v.push_back(descriptors->v[i]->Native());
            if (!v.empty()) impl->add(v);
        }
        CV4D_CATCH
    }

    virtual void __cdecl Train()        { CV4D_TRY if (impl) impl->train(); CV4D_CATCH }
    virtual void __cdecl Clear()        { CV4D_TRY if (impl) impl->clear(); CV4D_CATCH }
    virtual int  __cdecl IsEmpty()      { CV4D_TRY return impl ? (impl->empty() ? 1 : 0) : 1; CV4D_CATCH return 1; }
    virtual int  __cdecl IsMaskSupported()
    { CV4D_TRY return impl ? (impl->isMaskSupported() ? 1 : 0) : 0; CV4D_CATCH return 0; }
    virtual int  __cdecl GetTrainCount()
    { CV4D_TRY return impl ? (int)impl->getTrainDescriptors().size() : 0; CV4D_CATCH return 0; }
};

//==============================================================================
//  OcvCudaFastDetector / OcvCudaOrb：Feature2DAsync 系列
//  DetectAndCompute 输出关键点 GpuMat（内部表示），ConvertKp 转成 CPU 容器。
//  流程：DetectAndCompute(用 Null 流 = 阻塞) -> ConvertKp。
//==============================================================================
static void s_fast_detect(cv::Ptr<cv::cuda::FastFeatureDetector>& f,
                          const cv::cuda::GpuMat& img, const cv::cuda::GpuMat& mask,
                          OcvKeyPointVector* dst)
{
    std::vector<cv::KeyPoint> kps;
    f->detect(img, kps, mask);
    dst->v.reserve(kps.size());
    for (size_t i = 0; i < kps.size(); ++i)
        dst->v.push_back(cv4d::From(kps[i]));
}

class OcvCudaFastDetector
{
public:
    cv::Ptr<cv::cuda::FastFeatureDetector> impl;
    void __cdecl DestroySelf() { delete this; }

    // FAST 只检测不算描述子；SDK 的 detectAndComputeAsync 基类实现是
    // "not implemented"，必须走同步 detect()。实现抽独立函数避 C2712。
    virtual void __cdecl Detect(OcvGpuMat* image, OcvGpuMat* mask, OcvKeyPointVector* dst)
    {
        CV4D_TRY if (impl && image && dst)
        {
            cv::cuda::GpuMat m = mask ? GM(mask) : cv::cuda::GpuMat();
            s_fast_detect(impl, GM(image), m, dst);
        }
        CV4D_CATCH
    }

    virtual void __cdecl SetThreshold(int v)    { CV4D_TRY if (impl) impl->setThreshold(v); CV4D_CATCH }
    // 注意：cuda::FastFeatureDetector 只有 setThreshold 没有 getThreshold
    virtual void __cdecl SetMaxNumPoints(int v) { CV4D_TRY if (impl) impl->setMaxNumPoints(v); CV4D_CATCH }
    virtual int  __cdecl GetMaxNumPoints()      { CV4D_TRY return impl ? impl->getMaxNumPoints() : 0; CV4D_CATCH return 0; }
    virtual int  __cdecl DescriptorSize()       { CV4D_TRY return impl ? impl->descriptorSize() : 0; CV4D_CATCH return 0; }
};

static void s_orb_detect(cv::Ptr<cv::cuda::ORB>& f, const cv::cuda::GpuMat& img,
                         const cv::cuda::GpuMat& mask, OcvKeyPointVector* dst,
                         cv::cuda::GpuMat& desc)
{
    std::vector<cv::KeyPoint> kps;
    f->detectAndCompute(img, mask, kps, desc, false);
    dst->v.reserve(kps.size());
    for (size_t i = 0; i < kps.size(); ++i)
        dst->v.push_back(cv4d::From(kps[i]));
}

class OcvCudaOrb
{
public:
    cv::Ptr<cv::cuda::ORB> impl;
    void __cdecl DestroySelf() { delete this; }

    // 同步 detectAndCompute：kps 直出 CPU 容器，descriptors 出 GpuMat
    virtual void __cdecl DetectAndCompute(OcvGpuMat* image, OcvGpuMat* mask,
                                          OcvKeyPointVector* dst, OcvGpuMat* descriptors)
    {
        CV4D_TRY if (impl && image && dst && descriptors)
        {
            cv::cuda::GpuMat m = mask ? GM(mask) : cv::cuda::GpuMat();
            s_orb_detect(impl, GM(image), m, dst, GM(descriptors));
        }
        CV4D_CATCH
    }

    virtual void   __cdecl SetMaxFeatures(int v)  { CV4D_TRY if (impl) impl->setMaxFeatures(v); CV4D_CATCH }
    virtual int    __cdecl GetMaxFeatures()       { CV4D_TRY return impl ? impl->getMaxFeatures() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetScaleFactor(double v) { CV4D_TRY if (impl) impl->setScaleFactor(v); CV4D_CATCH }
    virtual double __cdecl GetScaleFactor()       { CV4D_TRY return impl ? impl->getScaleFactor() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetNLevels(int v)      { CV4D_TRY if (impl) impl->setNLevels(v); CV4D_CATCH }
    virtual int    __cdecl GetNLevels()           { CV4D_TRY return impl ? impl->getNLevels() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetEdgeThreshold(int v){ CV4D_TRY if (impl) impl->setEdgeThreshold(v); CV4D_CATCH }
    virtual int    __cdecl GetEdgeThreshold()     { CV4D_TRY return impl ? impl->getEdgeThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetFirstLevel(int v)   { CV4D_TRY if (impl) impl->setFirstLevel(v); CV4D_CATCH }
    virtual int    __cdecl GetFirstLevel()        { CV4D_TRY return impl ? impl->getFirstLevel() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetWTA_K(int v)        { CV4D_TRY if (impl) impl->setWTA_K(v); CV4D_CATCH }
    virtual int    __cdecl GetWTA_K()             { CV4D_TRY return impl ? impl->getWTA_K() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetScoreType(int v)    { CV4D_TRY if (impl) impl->setScoreType(v); CV4D_CATCH }
    virtual int    __cdecl GetScoreType()         { CV4D_TRY return impl ? impl->getScoreType() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetPatchSize(int v)    { CV4D_TRY if (impl) impl->setPatchSize(v); CV4D_CATCH }
    virtual int    __cdecl GetPatchSize()         { CV4D_TRY return impl ? impl->getPatchSize() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetFastThreshold(int v){ CV4D_TRY if (impl) impl->setFastThreshold(v); CV4D_CATCH }
    virtual int    __cdecl GetFastThreshold()     { CV4D_TRY return impl ? impl->getFastThreshold() : 0; CV4D_CATCH return 0; }
    virtual void   __cdecl SetBlurForDescriptor(int v) { CV4D_TRY if (impl) impl->setBlurForDescriptor(v != 0); CV4D_CATCH }
    virtual int    __cdecl GetBlurForDescriptor() { CV4D_TRY return impl ? (impl->getBlurForDescriptor() ? 1 : 0) : 0; CV4D_CATCH return 0; }
};

//==============================================================================
//  工厂导出
//==============================================================================
CV4D_API OcvCudaCornerness* __cdecl CreateOcvCudaHarrisCorner(int srcType, int blockSize,
                                                              int ksize, double k, int borderType)
{
    return CudaCreate<OcvCudaCornerness>([&]() {
        CV4D_TRY { OcvCudaCornerness* w = new OcvCudaCornerness();
                   w->impl = cv::cuda::createHarrisCorner(srcType, blockSize, ksize, k, borderType);
                   return w; } CV4D_CATCH return (OcvCudaCornerness*)nullptr;
    });
}

CV4D_API OcvCudaCornerness* __cdecl CreateOcvCudaMinEigenValCorner(int srcType, int blockSize,
                                                                   int ksize, int borderType)
{
    return CudaCreate<OcvCudaCornerness>([&]() {
        CV4D_TRY { OcvCudaCornerness* w = new OcvCudaCornerness();
                   w->impl = cv::cuda::createMinEigenValCorner(srcType, blockSize, ksize, borderType);
                   return w; } CV4D_CATCH return (OcvCudaCornerness*)nullptr;
    });
}

CV4D_API OcvCudaGoodFeatures* __cdecl CreateOcvCudaGoodFeatures(int srcType, int maxCorners,
        double qualityLevel, double minDistance, int blockSize, int useHarris, double harrisK)
{
    return CudaCreate<OcvCudaGoodFeatures>([&]() {
        CV4D_TRY { OcvCudaGoodFeatures* w = new OcvCudaGoodFeatures();
                   w->impl = cv::cuda::createGoodFeaturesToTrackDetector(srcType, maxCorners,
                             qualityLevel, minDistance, blockSize, useHarris != 0, harrisK);
                   return w; } CV4D_CATCH return (OcvCudaGoodFeatures*)nullptr;
    });
}

CV4D_API OcvCudaDescriptorMatcher* __cdecl CreateOcvCudaBFMatcher(int normType)
{
    return CudaCreate<OcvCudaDescriptorMatcher>([&]() {
        CV4D_TRY { OcvCudaDescriptorMatcher* w = new OcvCudaDescriptorMatcher();
                   w->impl = cv::cuda::DescriptorMatcher::createBFMatcher(normType);
                   return w; } CV4D_CATCH return (OcvCudaDescriptorMatcher*)nullptr;
    });
}

CV4D_API OcvCudaFastDetector* __cdecl CreateOcvCudaFast(int threshold, int nonmaxSuppression,
                                                        int type, int maxNPoints)
{
    return CudaCreate<OcvCudaFastDetector>([&]() {
        CV4D_TRY { OcvCudaFastDetector* w = new OcvCudaFastDetector();
                   w->impl = cv::cuda::FastFeatureDetector::create(threshold,
                             nonmaxSuppression != 0, type, maxNPoints);
                   return w; } CV4D_CATCH return (OcvCudaFastDetector*)nullptr;
    });
}

CV4D_API OcvCudaOrb* __cdecl CreateOcvCudaOrb(int nFeatures, double scaleFactor, int nLevels,
        int edgeThreshold, int firstLevel, int wtaK, int scoreType, int patchSize,
        int fastThreshold, int blurForDescriptor)
{
    return CudaCreate<OcvCudaOrb>([&]() {
        CV4D_TRY { OcvCudaOrb* w = new OcvCudaOrb();
                   w->impl = cv::cuda::ORB::create(nFeatures, (float)scaleFactor, nLevels,
                             edgeThreshold, firstLevel, wtaK, scoreType, patchSize,
                             fastThreshold, blurForDescriptor != 0);
                   return w; } CV4D_CATCH return (OcvCudaOrb*)nullptr;
    });
}

//------------------------------------------------------------------------------
//  销毁导出
//------------------------------------------------------------------------------
CV4D_API void __cdecl DestroyOcvCudaCornerness(OcvCudaCornerness* p)             { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaGoodFeatures(OcvCudaGoodFeatures* p)         { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaDescriptorMatcher(OcvCudaDescriptorMatcher* p){ if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaFastDetector(OcvCudaFastDetector* p)         { if (p) p->DestroySelf(); }
CV4D_API void __cdecl DestroyOcvCudaOrb(OcvCudaOrb* p)                           { if (p) p->DestroySelf(); }
