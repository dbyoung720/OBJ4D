//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_shape.cpp   (模块: shape —— 形状匹配 / 形状变换)
//------------------------------------------------------------------------------
//  包含：
//    · Shape_EMDL1                      EMD-L1 直方图距离
//    · OcvShapeContextDistanceExtractor Shape Context 形状距离
//    · OcvHausdorffDistanceExtractor    Hausdorff 形状距离
//    · OcvHistogramCostExtractor        直方图代价矩阵（Norm / EMD / Chi / EMDL1）
//    · OcvShapeTransformer              基类
//    · OcvThinPlateSplineShapeTransformer / OcvAffineTransformer
//
//  形状用轮廓表示：轮廓是 Nx1 CV_32SC2（或 vector<Point>）的 Mat。
//==============================================================================
#include "../common/ocv_common.h"

#include <opencv2/shape.hpp>
#include <opencv2/shape/emdL1.hpp>
#include <opencv2/shape/hist_cost.hpp>
#include <opencv2/shape/shape_distance.hpp>
#include <opencv2/shape/shape_transformer.hpp>

#include <vector>

using namespace cv4d;

namespace cv4d
{

//==============================================================================
//  ShapeTransformer 基类
//==============================================================================
class OcvShapeTransformer
{
public:
    OcvShapeTransformer(const cv::Ptr<cv::ShapeTransformer>& t) : p(t) {}

    void __cdecl DestroySelf() { delete this; }

    /// matches 由调用方给出（可用 Features 模块的匹配结果），也可是空容器
    virtual void __cdecl EstimateTransformation(OcvMat* transformingShape, OcvMat* targetShape,
                                                OcvDMatchVector* matches)
    {
        if (!p || !transformingShape || !targetShape || !matches) return;
        CV4D_TRY
            std::vector<cv::DMatch> m;
            m.reserve(matches->v.size());
            for (size_t i = 0; i < matches->v.size(); ++i)
            {
                const OcvDMatch& d = matches->v[i];
                cv::DMatch dm(d.queryIdx, d.trainIdx, d.distance);
                dm.imgIdx = d.imgIdx;
                m.push_back(dm);
            }
            p->estimateTransformation(M(transformingShape), M(targetShape), m);
        CV4D_CATCH
    }

    /// 对点集施加变换；output 非空时写结果，返回平均误差
    virtual float __cdecl ApplyTransformation(OcvMat* input, OcvMat* output)
    {
        if (!p || !input) return 0;
        CV4D_TRY
            if (output && !M(output).empty())
                return p->applyTransformation(M(input), M(output));
            cv::Mat tmp;
            return p->applyTransformation(M(input), tmp);
        CV4D_CATCH
        return -1;
    }

    /// 对整幅图像做形变（常用于可视化 TPS 网格）
    virtual void __cdecl WarpImage(OcvMat* transformingImage, OcvMat* output,
                                   int flags, int borderMode,
                                   double borderV0, double borderV1, double borderV2, double borderV3)
    {
        if (!p || !transformingImage || !output) return;
        CV4D_TRY
            p->warpImage(M(transformingImage), M(output), flags, borderMode,
                         cv::Scalar(borderV0, borderV1, borderV2, borderV3));
        CV4D_CATCH
    }

    cv::Ptr<cv::ShapeTransformer> p;
};

class OcvThinPlateSplineShapeTransformer : public OcvShapeTransformer
{
public:
    OcvThinPlateSplineShapeTransformer(const cv::Ptr<cv::ThinPlateSplineShapeTransformer>& t)
        : OcvShapeTransformer(t) {}

    virtual double __cdecl GetRegularizationParameter()
    {
        CV4D_TRY return Tps()->getRegularizationParameter(); CV4D_CATCH return 0;
    }
    virtual void __cdecl SetRegularizationParameter(double beta)
    {
        CV4D_TRY Tps()->setRegularizationParameter(beta); CV4D_CATCH
    }

private:
    cv::ThinPlateSplineShapeTransformer* Tps()
    {
        return dynamic_cast<cv::ThinPlateSplineShapeTransformer*>(p.get());
    }
};

class OcvAffineTransformer : public OcvShapeTransformer
{
public:
    OcvAffineTransformer(const cv::Ptr<cv::AffineTransformer>& t) : OcvShapeTransformer(t) {}

    virtual int __cdecl GetFullAffine()
    {
        CV4D_TRY return Aff()->getFullAffine() ? 1 : 0; CV4D_CATCH return 0;
    }
    virtual void __cdecl SetFullAffine(int v)
    {
        CV4D_TRY Aff()->setFullAffine(v != 0); CV4D_CATCH
    }

private:
    cv::AffineTransformer* Aff()
    {
        return dynamic_cast<cv::AffineTransformer*>(p.get());
    }
};

//==============================================================================
//  HistogramCostExtractor
//==============================================================================
class OcvHistogramCostExtractor
{
public:
    OcvHistogramCostExtractor(const cv::Ptr<cv::HistogramCostExtractor>& c) : p(c) {}

    void __cdecl DestroySelf() { delete this; }

    /// descriptors1: Nx1 CV_32F；costMatrix 输出 NxM CV_32F
    virtual void __cdecl BuildCostMatrix(OcvMat* descriptors1, OcvMat* descriptors2, OcvMat* costMatrix)
    {
        if (!p || !descriptors1 || !descriptors2 || !costMatrix) return;
        CV4D_TRY p->buildCostMatrix(M(descriptors1), M(descriptors2), M(costMatrix)); CV4D_CATCH
    }

    virtual void __cdecl SetNDummies(int v) { CV4D_TRY p->setNDummies(v); CV4D_CATCH }
    virtual int  __cdecl GetNDummies() { CV4D_TRY return p->getNDummies(); CV4D_CATCH return 0; }
    virtual void __cdecl SetDefaultCost(float v) { CV4D_TRY p->setDefaultCost(v); CV4D_CATCH }
    virtual float __cdecl GetDefaultCost() { CV4D_TRY return p->getDefaultCost(); CV4D_CATCH return 0; }

    cv::Ptr<cv::HistogramCostExtractor> p;
};

class OcvNormHistogramCostExtractor : public OcvHistogramCostExtractor
{
public:
    OcvNormHistogramCostExtractor(const cv::Ptr<cv::HistogramCostExtractor>& c)
        : OcvHistogramCostExtractor(c) {}

    virtual void __cdecl SetNormFlag(int v) { CV4D_TRY Norm()->setNormFlag(v); CV4D_CATCH }
    virtual int  __cdecl GetNormFlag() { CV4D_TRY return Norm()->getNormFlag(); CV4D_CATCH return 0; }

private:
    cv::NormHistogramCostExtractor* Norm()
    {
        return dynamic_cast<cv::NormHistogramCostExtractor*>(p.get());
    }
};

class OcvEMDHistogramCostExtractor : public OcvHistogramCostExtractor
{
public:
    OcvEMDHistogramCostExtractor(const cv::Ptr<cv::HistogramCostExtractor>& c)
        : OcvHistogramCostExtractor(c) {}

    virtual void __cdecl SetNormFlag(int v) { CV4D_TRY Emd()->setNormFlag(v); CV4D_CATCH }
    virtual int  __cdecl GetNormFlag() { CV4D_TRY return Emd()->getNormFlag(); CV4D_CATCH return 0; }

private:
    cv::EMDHistogramCostExtractor* Emd()
    {
        return dynamic_cast<cv::EMDHistogramCostExtractor*>(p.get());
    }
};

// Chi / EMDL1 没有 normFlag，直接复用基类接口
typedef OcvHistogramCostExtractor OcvChiHistogramCostExtractor;
typedef OcvHistogramCostExtractor OcvEMDL1HistogramCostExtractor;

//==============================================================================
//  ShapeDistanceExtractor 基类 + 两种实现
//==============================================================================
class OcvShapeDistanceExtractor
{
public:
    OcvShapeDistanceExtractor(const cv::Ptr<cv::ShapeDistanceExtractor>& d) : p(d) {}

    void __cdecl DestroySelf() { delete this; }

    /// 两个轮廓（Nx1 CV_32SC2）之间的距离
    virtual float __cdecl ComputeDistance(OcvMat* contour1, OcvMat* contour2)
    {
        if (!p || !contour1 || !contour2) return -1;
        CV4D_TRY return p->computeDistance(M(contour1), M(contour2)); CV4D_CATCH return -1;
    }

    cv::Ptr<cv::ShapeDistanceExtractor> p;
};

class OcvShapeContextDistanceExtractor : public OcvShapeDistanceExtractor
{
public:
    OcvShapeContextDistanceExtractor(const cv::Ptr<cv::ShapeContextDistanceExtractor>& d)
        : OcvShapeDistanceExtractor(d) {}

    virtual void  __cdecl SetAngularBins(int v)  { CV4D_TRY Sc()->setAngularBins(v); CV4D_CATCH }
    virtual int   __cdecl GetAngularBins()       { CV4D_TRY return Sc()->getAngularBins(); CV4D_CATCH return 0; }
    virtual void  __cdecl SetRadialBins(int v)   { CV4D_TRY Sc()->setRadialBins(v); CV4D_CATCH }
    virtual int   __cdecl GetRadialBins()        { CV4D_TRY return Sc()->getRadialBins(); CV4D_CATCH return 0; }
    virtual void  __cdecl SetInnerRadius(float v){ CV4D_TRY Sc()->setInnerRadius(v); CV4D_CATCH }
    virtual float __cdecl GetInnerRadius()       { CV4D_TRY return Sc()->getInnerRadius(); CV4D_CATCH return 0; }
    virtual void  __cdecl SetOuterRadius(float v){ CV4D_TRY Sc()->setOuterRadius(v); CV4D_CATCH }
    virtual float __cdecl GetOuterRadius()       { CV4D_TRY return Sc()->getOuterRadius(); CV4D_CATCH return 0; }
    virtual void  __cdecl SetRotationInvariant(int v) { CV4D_TRY Sc()->setRotationInvariant(v != 0); CV4D_CATCH }
    virtual int   __cdecl GetRotationInvariant() { CV4D_TRY return Sc()->getRotationInvariant() ? 1 : 0; CV4D_CATCH return 0; }
    virtual void  __cdecl SetShapeContextWeight(float v) { CV4D_TRY Sc()->setShapeContextWeight(v); CV4D_CATCH }
    virtual float __cdecl GetShapeContextWeight() { CV4D_TRY return Sc()->getShapeContextWeight(); CV4D_CATCH return 0; }
    virtual void  __cdecl SetImageAppearanceWeight(float v) { CV4D_TRY Sc()->setImageAppearanceWeight(v); CV4D_CATCH }
    virtual float __cdecl GetImageAppearanceWeight() { CV4D_TRY return Sc()->getImageAppearanceWeight(); CV4D_CATCH return 0; }
    virtual void  __cdecl SetBendingEnergyWeight(float v) { CV4D_TRY Sc()->setBendingEnergyWeight(v); CV4D_CATCH }
    virtual float __cdecl GetBendingEnergyWeight() { CV4D_TRY return Sc()->getBendingEnergyWeight(); CV4D_CATCH return 0; }

    /// 外观代价需要两张原图（与轮廓对应）
    virtual void __cdecl SetImages(OcvMat* image1, OcvMat* image2)
    {
        if (!image1 || !image2) return;
        CV4D_TRY Sc()->setImages(M(image1), M(image2)); CV4D_CATCH
    }
    virtual void __cdecl GetImages(OcvMat* image1, OcvMat* image2)
    {
        if (!image1 || !image2) return;
        CV4D_TRY Sc()->getImages(M(image1), M(image2)); CV4D_CATCH
    }

    virtual void __cdecl SetIterations(int v) { CV4D_TRY Sc()->setIterations(v); CV4D_CATCH }
    virtual int  __cdecl GetIterations() { CV4D_TRY return Sc()->getIterations(); CV4D_CATCH return 0; }
    virtual void __cdecl SetStdDev(float v) { CV4D_TRY Sc()->setStdDev(v); CV4D_CATCH }
    virtual float __cdecl GetStdDev() { CV4D_TRY return Sc()->getStdDev(); CV4D_CATCH return 0; }

    /// 换代价矩阵算法（传 nil 则保持原样）
    virtual void __cdecl SetCostExtractor(OcvHistogramCostExtractor* c)
    {
        if (!c) return;
        CV4D_TRY Sc()->setCostExtractor(c->p); CV4D_CATCH
    }
    /// 换形状变换算法（TPS / Affine）
    virtual void __cdecl SetTransformAlgorithm(OcvShapeTransformer* t)
    {
        if (!t) return;
        CV4D_TRY Sc()->setTransformAlgorithm(t->p); CV4D_CATCH
    }

private:
    cv::ShapeContextDistanceExtractor* Sc()
    {
        return dynamic_cast<cv::ShapeContextDistanceExtractor*>(p.get());
    }
};

class OcvHausdorffDistanceExtractor : public OcvShapeDistanceExtractor
{
public:
    OcvHausdorffDistanceExtractor(const cv::Ptr<cv::HausdorffDistanceExtractor>& d)
        : OcvShapeDistanceExtractor(d) {}

    virtual void  __cdecl SetDistanceFlag(int v) { CV4D_TRY Hd()->setDistanceFlag(v); CV4D_CATCH }
    virtual int   __cdecl GetDistanceFlag() { CV4D_TRY return Hd()->getDistanceFlag(); CV4D_CATCH return 0; }
    virtual void  __cdecl SetRankProportion(float v) { CV4D_TRY Hd()->setRankProportion(v); CV4D_CATCH }
    virtual float __cdecl GetRankProportion() { CV4D_TRY return Hd()->getRankProportion(); CV4D_CATCH return 0; }

private:
    cv::HausdorffDistanceExtractor* Hd()
    {
        return dynamic_cast<cv::HausdorffDistanceExtractor*>(p.get());
    }
};

} // namespace cv4d

//==============================================================================
//  自由函数
//==============================================================================

/// 两个直方图签名（单列浮点矩阵）之间的 EMD-L1 距离

//==============================================================================
//  工厂 / 销毁
//==============================================================================

CV4D_API OcvShapeContextDistanceExtractor* __cdecl CreateOcvShapeContextDistanceExtractor(
    int nAngularBins, int nRadialBins, float innerRadius, float outerRadius, int iterations)
{
    CV4D_TRY
        cv::Ptr<cv::ShapeContextDistanceExtractor> d =
            cv::createShapeContextDistanceExtractor(nAngularBins, nRadialBins,
                                                    innerRadius, outerRadius, iterations);
        if (d.empty()) return nullptr;
        return new OcvShapeContextDistanceExtractor(d);
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvHausdorffDistanceExtractor* __cdecl CreateOcvHausdorffDistanceExtractor(
    int distanceFlag, float rankProp)
{
    CV4D_TRY
        cv::Ptr<cv::HausdorffDistanceExtractor> d =
            cv::createHausdorffDistanceExtractor(distanceFlag, rankProp);
        if (d.empty()) return nullptr;
        return new OcvHausdorffDistanceExtractor(d);
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvShapeDistanceExtractor(OcvShapeDistanceExtractor* p)
{
    if (p) p->DestroySelf();
}

CV4D_API OcvThinPlateSplineShapeTransformer* __cdecl CreateOcvThinPlateSplineShapeTransformer(
    double regularizationParameter)
{
    CV4D_TRY
        cv::Ptr<cv::ThinPlateSplineShapeTransformer> t =
            cv::createThinPlateSplineShapeTransformer(regularizationParameter);
        if (t.empty()) return nullptr;
        return new OcvThinPlateSplineShapeTransformer(t);
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvAffineTransformer* __cdecl CreateOcvAffineTransformer(int fullAffine)
{
    CV4D_TRY
        cv::Ptr<cv::AffineTransformer> t = cv::createAffineTransformer(fullAffine != 0);
        if (t.empty()) return nullptr;
        return new OcvAffineTransformer(t);
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvShapeTransformer(OcvShapeTransformer* p)
{
    if (p) p->DestroySelf();
}

CV4D_API OcvNormHistogramCostExtractor* __cdecl CreateOcvNormHistogramCostExtractor(
    int flag, int nDummies, float defaultCost)
{
    CV4D_TRY
        cv::Ptr<cv::HistogramCostExtractor> c =
            cv::createNormHistogramCostExtractor(flag, nDummies, defaultCost);
        if (c.empty()) return nullptr;
        return new OcvNormHistogramCostExtractor(c);
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvEMDHistogramCostExtractor* __cdecl CreateOcvEMDHistogramCostExtractor(
    int flag, int nDummies, float defaultCost)
{
    CV4D_TRY
        cv::Ptr<cv::HistogramCostExtractor> c =
            cv::createEMDHistogramCostExtractor(flag, nDummies, defaultCost);
        if (c.empty()) return nullptr;
        return new OcvEMDHistogramCostExtractor(c);
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvChiHistogramCostExtractor* __cdecl CreateOcvChiHistogramCostExtractor(
    int nDummies, float defaultCost)
{
    CV4D_TRY
        cv::Ptr<cv::HistogramCostExtractor> c =
            cv::createChiHistogramCostExtractor(nDummies, defaultCost);
        if (c.empty()) return nullptr;
        return new OcvChiHistogramCostExtractor(c);
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvEMDL1HistogramCostExtractor* __cdecl CreateOcvEMDL1HistogramCostExtractor(
    int nDummies, float defaultCost)
{
    CV4D_TRY
        cv::Ptr<cv::HistogramCostExtractor> c =
            cv::createEMDL1HistogramCostExtractor(nDummies, defaultCost);
        if (c.empty()) return nullptr;
        return new OcvEMDL1HistogramCostExtractor(c);
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvHistogramCostExtractor(OcvHistogramCostExtractor* p)
{
    if (p) p->DestroySelf();
}

//==============================================================================
//  OcvShape : Shape 模块的纯函数集合
//    Delphi 端 OcvShape 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvShape
{
public:
    virtual float __cdecl EMDL1(OcvMat* signature1, OcvMat* signature2)
    {
        if (!signature1 || !signature2) return -1.0f;
        CV4D_TRY return cv::EMDL1(M(signature1), M(signature2)); CV4D_CATCH return -1.0f;
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvShape* __cdecl CreateOcvShape()
{
    static OcvShape* inst = new OcvShape();
    return inst;
}

// OcvShape 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvShape(OcvShape* p)
{
    (void)p;
}
