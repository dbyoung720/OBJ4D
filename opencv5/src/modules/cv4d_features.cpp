//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_features.cpp   (模块: features 特征检测与匹配)
//  内容: Feature2D (SIFT / ORB / FAST / GFTT / MSER)、描述子匹配、绘制
//  注意: OpenCV 5 把 4.x 的 features2d 合并为 features 模块
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/features.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
// OcvFeature2D : 特征检测器 / 描述子提取器
//------------------------------------------------------------------------------
#include "../common/ocv_features.h"

CV4D_API OcvFeature2D* __cdecl CreateOcvSIFT(int nfeatures, int nOctaveLayers,
                                             double contrastThreshold, double edgeThreshold,
                                             double sigma)
{
    CV4D_TRY
        return new OcvFeature2D(cv::SIFT::create(nfeatures, nOctaveLayers, contrastThreshold,
                                                 edgeThreshold, sigma));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvFeature2D* __cdecl CreateOcvORB(int nfeatures, double scaleFactor, int nlevels,
                                            int edgeThreshold, int firstLevel, int wtaK,
                                            int scoreType, int patchSize, int fastThreshold)
{
    CV4D_TRY
        return new OcvFeature2D(cv::ORB::create(nfeatures, (float)scaleFactor, nlevels, edgeThreshold,
                                                firstLevel, wtaK,
                                                (cv::ORB::ScoreType)scoreType, patchSize, fastThreshold));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvFeature2D* __cdecl CreateOcvFastFeatureDetector(int threshold, int nonmaxSuppression, int type)
{
    CV4D_TRY
        return new OcvFeature2D(cv::FastFeatureDetector::create(
            threshold, nonmaxSuppression != 0, (cv::FastFeatureDetector::DetectorType)type));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvFeature2D* __cdecl CreateOcvGFTTDetector(int maxCorners, double qualityLevel,
                                                     double minDistance, int blockSize,
                                                     int useHarrisDetector, double k)
{
    CV4D_TRY
        return new OcvFeature2D(cv::GFTTDetector::create(maxCorners, qualityLevel, minDistance,
                                                         blockSize, useHarrisDetector != 0, k));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvFeature2D* __cdecl CreateOcvMSER(int delta, int minArea, int maxArea,
                                             double maxVariation, double minDiversity)
{
    CV4D_TRY
        return new OcvFeature2D(cv::MSER::create(delta, minArea, maxArea, maxVariation, minDiversity));
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvFeature2D(OcvFeature2D* p)
{
    if (p) p->DestroySelf();
}

//------------------------------------------------------------------------------
// OcvDescriptorMatcher
//------------------------------------------------------------------------------

/// normType: NORM_L1 / NORM_L2 / NORM_HAMMING / NORM_HAMMING2
CV4D_API OcvDescriptorMatcher* __cdecl CreateOcvBFMatcher(int normType, int crossCheck)
{
    CV4D_TRY
        return new OcvDescriptorMatcher(cv::BFMatcher::create(normType, crossCheck != 0));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvDescriptorMatcher* __cdecl CreateOcvFlannBasedMatcher()
{
    CV4D_TRY
        return new OcvDescriptorMatcher(cv::FlannBasedMatcher::create());
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvDescriptorMatcher(OcvDescriptorMatcher* p)
{
    if (p) p->DestroySelf();
}

//------------------------------------------------------------------------------
// 绘制
//------------------------------------------------------------------------------

/// 按距离阈值筛选匹配（Lowe's ratio test 也在这里做：ratio>0 时使用 knn 结果）

/// Lowe 比值检验：输入 KnnMatch(k=2) 的压平结果与 counts，输出筛选后的匹配

//------------------------------------------------------------------------------
// OpenCV 5 新增的深度模型特征（需要下载对应 onnx 模型文件）
//------------------------------------------------------------------------------
CV4D_API OcvFeature2D* __cdecl CreateOcvDISK(const char* modelPath, int maxKeypoints,
                                             double scoreThreshold, int imageW, int imageH,
                                             int backendId, int targetId)
{
    CV4D_TRY
        return new OcvFeature2D(cv::DISK::create(modelPath ? modelPath : "", maxKeypoints,
                                                 (float)scoreThreshold,
                                                 cv::Size(imageW, imageH),
                                                 backendId, targetId));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvFeature2D* __cdecl CreateOcvXFeat(const char* modelPath, int maxKeypoints,
                                              double scoreThreshold, int inputW, int inputH,
                                              int backendId, int targetId)
{
    CV4D_TRY
        return new OcvFeature2D(cv::XFeat::create(modelPath ? modelPath : "", maxKeypoints,
                                                  (float)scoreThreshold,
                                                  cv::Size(inputW, inputH),
                                                  backendId, targetId));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvFeature2D* __cdecl CreateOcvALIKED(const char* modelPath, int backendId,
                                               int targetId)
{
    CV4D_TRY
        cv::ALIKED::Params prm;
        prm.backend = backendId;
        prm.target  = targetId;
        return new OcvFeature2D(cv::ALIKED::create(modelPath ? modelPath : "", prm));
    CV4D_CATCH
    return nullptr;
}

/// LightGlue 匹配器（基于 onnx 模型，替代传统 BF/FLANN）
CV4D_API OcvDescriptorMatcher* __cdecl CreateOcvLightGlueMatcher(const char* modelPath,
                                                                double scoreThreshold,
                                                                int backendId, int targetId,
                                                                int type)
{
    CV4D_TRY
        cv::Ptr<cv::DescriptorMatcher> mm = cv::LightGlueMatcher::create(
            modelPath ? modelPath : "", (float)scoreThreshold, backendId, targetId, type);
        return new OcvDescriptorMatcher(mm);
    CV4D_CATCH
    return nullptr;
}

//==============================================================================
//  OcvFeatures : Features 模块的纯函数集合
//    Delphi 端 OcvFeatures 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvFeatures
{
public:
    virtual void __cdecl DrawKeypoints(OcvMat* image, OcvKeyPointVector* kps, OcvMat* outImage,
                                             double b, double g, double r, double a, int flags
    )
    {
        if (!image || !kps || !outImage) return;
        CV4D_TRY
            std::vector<cv::KeyPoint> v;
            v.reserve(kps->v.size());
            for (size_t i = 0; i < kps->v.size(); ++i) v.push_back(To(kps->v[i]));
            cv::drawKeypoints(M(image), v, M(outImage), cv::Scalar(b, g, r, a),
                              (cv::DrawMatchesFlags)flags);
        CV4D_CATCH
    }
    virtual void __cdecl DrawMatches(OcvMat* img1, OcvKeyPointVector* kps1,
                                           OcvMat* img2, OcvKeyPointVector* kps2,
                                           OcvDMatchVector* matches, OcvMat* outImg,
                                           double mb, double mg, double mr, double ma,
                                           double sb, double sg, double sr, double sa, int flags
    )
    {
        if (!img1 || !kps1 || !img2 || !kps2 || !matches || !outImg) return;
        CV4D_TRY
            std::vector<cv::KeyPoint> k1, k2;
            std::vector<cv::DMatch> dm;
            for (size_t i = 0; i < kps1->v.size(); ++i) k1.push_back(To(kps1->v[i]));
            for (size_t i = 0; i < kps2->v.size(); ++i) k2.push_back(To(kps2->v[i]));
            for (size_t i = 0; i < matches->v.size(); ++i)
            {
                const OcvDMatch& d = matches->v[i];
                dm.push_back(cv::DMatch(d.queryIdx, d.trainIdx, d.imgIdx, d.distance));
            }
            cv::drawMatches(M(img1), k1, M(img2), k2, dm, M(outImg),
                            cv::Scalar(mb, mg, mr, ma), cv::Scalar(sb, sg, sr, sa),
                            std::vector<char>(), (cv::DrawMatchesFlags)flags);
        CV4D_CATCH
    }
    virtual int __cdecl FilterMatchesByDistance(OcvDMatchVector* matches, double maxDistance)
    {
        if (!matches) return 0;
        CV4D_TRY
            std::vector<OcvDMatch> keep;
            keep.reserve(matches->v.size());
            for (size_t i = 0; i < matches->v.size(); ++i)
                if (matches->v[i].distance <= maxDistance) keep.push_back(matches->v[i]);
            matches->v.swap(keep);
            return (int)matches->v.size();
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl RatioTest(OcvDMatchVector* knnMatches, OcvIntVector* counts,
                                        double ratio, OcvDMatchVector* outMatches
    )
    {
        if (!knnMatches || !counts || !outMatches) return 0;
        CV4D_TRY
            outMatches->v.clear();
            int idx = 0;
            for (size_t i = 0; i < counts->v.size(); ++i)
            {
                int n = counts->v[i];
                if (n >= 2 && idx + 1 < (int)knnMatches->v.size())
                {
                    const OcvDMatch& m0 = knnMatches->v[idx];
                    const OcvDMatch& m1 = knnMatches->v[idx + 1];
                    if (m0.distance < ratio * m1.distance) outMatches->v.push_back(m0);
                }
                idx += n;
            }
            return (int)outMatches->v.size();
        CV4D_CATCH
        return 0;
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvFeatures* __cdecl CreateOcvFeatures()
{
    static OcvFeatures* inst = new OcvFeatures();
    return inst;
}

// OcvFeatures 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvFeatures(OcvFeatures* p)
{
    (void)p;
}
