//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: ocv_features.h
//  说明: 特征检测 / 描述子匹配的包裹类（features 与 xfeatures2d 共用）。
//        放在公共头中，任何需要产出 OcvFeature2D* 的模块都可以直接构造。
//==============================================================================
#ifndef CV4D_OCV_FEATURES_H
#define CV4D_OCV_FEATURES_H

#include "ocv_common.h"
#include <opencv2/features.hpp>

namespace cv4d {

//------------------------------------------------------------------------------
// OcvFeature2D : 特征检测器 / 描述子提取器
//------------------------------------------------------------------------------
class OcvFeature2D
{
public:
    OcvFeature2D(const cv::Ptr<cv::Feature2D>& f) : feat(f) {}

    virtual void __cdecl Detect(OcvMat* image, OcvMat* mask, OcvKeyPointVector* kps)
    {
        if (!image || !kps) return;
        CV4D_TRY
            std::vector<cv::KeyPoint> out;
            feat->detect(M(image), out, mask ? M(mask) : cv::noArray());
            kps->v.clear();
            kps->v.reserve(out.size());
            for (size_t i = 0; i < out.size(); ++i) kps->v.push_back(From(out[i]));
        CV4D_CATCH
    }
    virtual void __cdecl Compute(OcvMat* image, OcvKeyPointVector* kps, OcvMat* descriptors)
    {
        if (!image || !kps || !descriptors) return;
        CV4D_TRY
            std::vector<cv::KeyPoint> in, out;
            in.reserve(kps->v.size());
            for (size_t i = 0; i < kps->v.size(); ++i) in.push_back(To(kps->v[i]));
            feat->compute(M(image), in, M(descriptors));
            kps->v.clear();
            kps->v.reserve(in.size());
            for (size_t i = 0; i < in.size(); ++i) kps->v.push_back(From(in[i]));
        CV4D_CATCH
    }
    virtual void __cdecl DetectAndCompute(OcvMat* image, OcvMat* mask, OcvKeyPointVector* kps,
                                          OcvMat* descriptors, bool useProvidedKeypoints)
    {
        if (!image || !kps || !descriptors) return;
        CV4D_TRY
            std::vector<cv::KeyPoint> in, out;
            if (useProvidedKeypoints)
            {
                in.reserve(kps->v.size());
                for (size_t i = 0; i < kps->v.size(); ++i) in.push_back(To(kps->v[i]));
            }
            feat->detectAndCompute(M(image), mask ? M(mask) : cv::noArray(),
                                   in, M(descriptors), useProvidedKeypoints);
            kps->v.clear();
            kps->v.reserve(in.size());
            for (size_t i = 0; i < in.size(); ++i) kps->v.push_back(From(in[i]));
        CV4D_CATCH
    }
    virtual int __cdecl DescriptorSize()
    {
        CV4D_TRY return feat->descriptorSize(); CV4D_CATCH
        return 0;
    }
    virtual int __cdecl DescriptorType()
    {
        CV4D_TRY return feat->descriptorType(); CV4D_CATCH
        return 0;
    }
    virtual int __cdecl DefaultNorm()
    {
        CV4D_TRY return feat->defaultNorm(); CV4D_CATCH
        return 0;
    }
    virtual const char* __cdecl GetDefaultName()
    {
        static thread_local std::string name;
        CV4D_TRY name = feat->getDefaultName(); CV4D_CATCH name.clear();
        return name.c_str();
    }

    cv::Ptr<cv::Feature2D> feat;
    void __cdecl DestroySelf() { delete this; }
};

//------------------------------------------------------------------------------
// OcvDescriptorMatcher
//------------------------------------------------------------------------------
class OcvDescriptorMatcher
{
public:
    OcvDescriptorMatcher(const cv::Ptr<cv::DescriptorMatcher>& m) : matcher(m) {}

    virtual void __cdecl Match(OcvMat* query, OcvMat* train, OcvDMatchVector* matches, OcvMat* mask)
    {
        if (!query || !train || !matches) return;
        CV4D_TRY
            std::vector<cv::DMatch> out;
            matcher->match(M(query), M(train), out, mask ? M(mask) : cv::noArray());
            matches->v.clear();
            matches->v.reserve(out.size());
            for (size_t i = 0; i < out.size(); ++i) matches->v.push_back(From(out[i]));
        CV4D_CATCH
    }
    // 每个查询描述子的前 k 个匹配，结果压平放入 matches，counts 为每个查询的匹配数
    virtual void __cdecl KnnMatch(OcvMat* query, OcvMat* train, int k,
                                  OcvDMatchVector* matches, OcvIntVector* counts)
    {
        if (!query || !train || !matches) return;
        CV4D_TRY
            std::vector<std::vector<cv::DMatch> > out;
            matcher->knnMatch(M(query), M(train), out, k);
            matches->v.clear();
            if (counts) counts->v.clear();
            for (size_t i = 0; i < out.size(); ++i)
            {
                if (counts) counts->v.push_back((int)out[i].size());
                for (size_t j = 0; j < out[i].size(); ++j) matches->v.push_back(From(out[i][j]));
            }
        CV4D_CATCH
    }
    virtual void __cdecl Add(OcvMatVector* descriptors)
    {
        if (!descriptors) return;
        CV4D_TRY
            std::vector<cv::Mat> v;
            for (size_t i = 0; i < descriptors->v.size(); ++i) v.push_back(descriptors->v[i]->Native());
            matcher->add(v);
        CV4D_CATCH
    }
    virtual void __cdecl Train()
    {
        CV4D_TRY matcher->train(); CV4D_CATCH
    }
    virtual void __cdecl Clear()
    {
        CV4D_TRY matcher->clear(); CV4D_CATCH
    }
    virtual int __cdecl IsMaskSupported()
    {
        CV4D_TRY return matcher->isMaskSupported() ? 1 : 0; CV4D_CATCH
        return 0;
    }

    cv::Ptr<cv::DescriptorMatcher> matcher;
    void __cdecl DestroySelf() { delete this; }
};

} // namespace cv4d

using cv4d::OcvFeature2D;
using cv4d::OcvDescriptorMatcher;

#endif // CV4D_OCV_FEATURES_H
