//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_xfeatures2d.cpp   (模块: xfeatures2d 扩展特征)
//------------------------------------------------------------------------------
//  内容: OpenCV contrib 中额外的特征检测器 / 描述子提取器。
//        全部返回 OcvFeature2D*，与 features 模块的 SIFT / ORB 用法完全一致，
//        因此可以直接套用 Features_DrawKeypoints / OcvDescriptorMatcher 等。
//==============================================================================
#include "../common/ocv_common.h"
#include "../common/ocv_features.h"
#include <opencv2/xfeatures2d.hpp>

using namespace cv4d;

#define XF2D(expr)                                                          \
    CV4D_TRY                                                                \
        cv::Ptr<cv::Feature2D> f = (expr);                                  \
        return new OcvFeature2D(f);                                         \
    CV4D_CATCH                                                              \
    return nullptr;

//--- 描述子提取器 -------------------------------------------------------
CV4D_API OcvFeature2D* __cdecl CreateOcvFREAK(int orientationNormalized,
                                              int scaleNormalized, double patternScale,
                                              int nOctaves)
{
    XF2D(cv::xfeatures2d::FREAK::create(orientationNormalized != 0, scaleNormalized != 0,
                                        (float)patternScale, nOctaves))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvStarDetector(int maxSize, int responseThreshold,
                                                     int lineThresholdProjected,
                                                     int lineThresholdBinarized,
                                                     int suppressNonmaxSize)
{
    XF2D(cv::xfeatures2d::StarDetector::create(maxSize, responseThreshold,
                                               lineThresholdProjected, lineThresholdBinarized,
                                               suppressNonmaxSize))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvBriefDescriptorExtractor(int bytes, int useOrientation)
{
    XF2D(cv::xfeatures2d::BriefDescriptorExtractor::create(bytes, useOrientation != 0))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvLUCID(int lucidKernel, int blurKernel)
{
    XF2D(cv::xfeatures2d::LUCID::create(lucidKernel, blurKernel))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvLATCH(int bytes, int rotationInvariance,
                                              int halfSsdSize, double sigma)
{
    XF2D(cv::xfeatures2d::LATCH::create(bytes, rotationInvariance != 0, halfSsdSize, sigma))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvBEBLID(double scaleFactor, int nBits)
{
    XF2D(cv::xfeatures2d::BEBLID::create((float)scaleFactor, nBits))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvTEBLID(double scaleFactor, int nBits)
{
    XF2D(cv::xfeatures2d::TEBLID::create((float)scaleFactor, nBits))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvDAISY(double radius, int qRadius, int qTheta,
                                              int qHist, int norm, int interpolation,
                                              int useOrientation)
{
    XF2D(cv::xfeatures2d::DAISY::create((float)radius, qRadius, qTheta, qHist,
                                        (cv::xfeatures2d::DAISY::NormalizationType)norm,
                                        cv::noArray(), interpolation != 0,
                                        useOrientation != 0))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvMSDDetector(int patchRadius, int searchAreaRadius,
                                                    int nmsRadius, int nmsScaleRadius,
                                                    double thSaliency, int kNN,
                                                    double scaleFactor, int nScales,
                                                    int computeOrientation)
{
    XF2D(cv::xfeatures2d::MSDDetector::create(patchRadius, searchAreaRadius, nmsRadius,
                                              nmsScaleRadius, (float)thSaliency, kNN,
                                              (float)scaleFactor, nScales,
                                              computeOrientation != 0))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvVGG(int desc, double isigma, int imgNormalize,
                                            int useScaleOrientation, double scaleFactor,
                                            int dscNormalize)
{
    XF2D(cv::xfeatures2d::VGG::create(desc, (float)isigma, imgNormalize != 0,
                                      useScaleOrientation != 0, (float)scaleFactor,
                                      dscNormalize != 0))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvBoostDesc(int desc, int useScaleOrientation,
                                                  double scaleFactor)
{
    XF2D(cv::xfeatures2d::BoostDesc::create(desc, useScaleOrientation != 0,
                                            (float)scaleFactor))
}

//--- 检测器 -------------------------------------------------------------
CV4D_API OcvFeature2D* __cdecl CreateOcvHarrisLaplace(int numOctaves, double cornThresh,
                                                      double dogThresh, int maxCorners,
                                                      int numLayers)
{
    XF2D(cv::xfeatures2d::HarrisLaplaceFeatureDetector::create(
             numOctaves, (float)cornThresh, (float)dogThresh, maxCorners, numLayers))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvTBMR(int minArea, double maxAreaRelative,
                                             double scaleFactor, int nScales)
{
    XF2D(cv::xfeatures2d::TBMR::create(minArea, (float)maxAreaRelative,
                                       (float)scaleFactor, nScales))
}

//--- features 模块中同名算法的补充参数版本 -------------------------------
CV4D_API OcvFeature2D* __cdecl CreateOcvBRISK(int thresh, int octaves, double patternScale)
{
    XF2D(cv::xfeatures2d::BRISK::create(thresh, octaves, (float)patternScale))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvAgastFeatureDetector(int threshold,
                                                             int nonmaxSuppression,
                                                             int type)
{
    XF2D(cv::xfeatures2d::AgastFeatureDetector::create(threshold, nonmaxSuppression != 0,
                                          (cv::xfeatures2d::AgastFeatureDetector::DetectorType)type))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvKAZE(int extended, int upright, double threshold,
                                             int nOctaves, int nOctaveLayers,
                                             int diffusivity)
{
    XF2D(cv::xfeatures2d::KAZE::create(extended != 0, upright != 0, (float)threshold,
                          nOctaves, nOctaveLayers,
                          (cv::xfeatures2d::KAZE::DiffusivityType)diffusivity))
}

CV4D_API OcvFeature2D* __cdecl CreateOcvAKAZE(int descriptorType, int descriptorSize,
                                              int descriptorChannels, double threshold,
                                              int nOctaves, int nOctaveLayers,
                                              int diffusivity, int maxPoints)
{
    XF2D(cv::xfeatures2d::AKAZE::create((cv::xfeatures2d::AKAZE::DescriptorType)descriptorType, descriptorSize,
                           descriptorChannels, (float)threshold, nOctaves, nOctaveLayers,
                           (cv::xfeatures2d::KAZE::DiffusivityType)diffusivity, maxPoints))
}

#undef XF2D
