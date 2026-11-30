//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_surface_matching.cpp   (模块: surface_matching 三维表面匹配)
//------------------------------------------------------------------------------
//  说明: 两条互补的 3D 配准路线:
//          PPF3DDetector —— 基于点对特征（PPF）的全局粗匹配，拿初始位姿
//          ICP           —— 迭代最近点，精配准
//        输入点云是 Nx6 的 CV_32F，每行 x y z nx ny nz（坐标 + 法向）。
//  典型用法:
//    det := CreateOcvPPF3DDetector(0.025, 0.05, 30);
//    det.TrainModel(modelPC);
//    det.Match(scenePC, poses, 0.2, 0.03);
//    icp.RegisterModelToScene(modelPC, scenePC, res, pose4x4);
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/surface_matching.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
//  Pose3D：一个位姿（4x4 齐次矩阵 + 匹配统计）
//------------------------------------------------------------------------------
class OcvPose3D
{
public:
    cv::ppf_match_3d::Pose3DPtr impl;

    OcvPose3D() : impl(cv::makePtr<cv::ppf_match_3d::Pose3D>()) {}
    explicit OcvPose3D(const cv::ppf_match_3d::Pose3DPtr& p) : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    virtual double __cdecl GetAlpha()
    { return impl ? impl->alpha : 0.0; }
    virtual void __cdecl SetAlpha(double v)
    { if (impl) impl->alpha = v; }

    /// 配准残差（PPF 里越小越好）
    virtual double __cdecl GetResidual()
    { return impl ? impl->residual : 0.0; }
    virtual void __cdecl SetResidual(double v)
    { if (impl) impl->residual = v; }

    virtual double __cdecl GetAngle()
    { return impl ? impl->angle : 0.0; }

    virtual int __cdecl GetModelIndex()
    { return impl ? (int)impl->modelIndex : 0; }
    virtual void __cdecl SetModelIndex(int v)
    { if (impl) impl->modelIndex = (size_t)(v < 0 ? 0 : v); }

    virtual int __cdecl GetNumVotes()
    { return impl ? (int)impl->numVotes : 0; }

    /// 4x4 CV_64F 齐次变换矩阵
    virtual void __cdecl GetPose(OcvMat* dst)
    {
        if (!impl || !dst) return;
        dst->Native() = cv::Mat(impl->pose);
    }

    virtual void __cdecl SetPose(OcvMat* src)
    {
        if (!impl || !src) return;
        CV4D_TRY
            cv::Mat m = M(src);
            if (m.rows != 4 || m.cols != 4) return;
            cv::Mat md;
            m.convertTo(md, CV_64F);
            cv::Matx44d p;
            for (int y = 0; y < 4; ++y)
                for (int x = 0; x < 4; ++x)
                    p(y, x) = md.at<double>(y, x);
            impl->updatePose(p);
        CV4D_CATCH
    }

    /// 与 SetPose 等价，保留 Pose3D 原始命名
    virtual void __cdecl UpdatePose(OcvMat* src) { SetPose(src); }

    /// 左乘增量变换
    virtual void __cdecl AppendPose(OcvMat* inc)
    {
        if (!impl || !inc) return;
        CV4D_TRY
            cv::Mat m = M(inc);
            if (m.rows != 4 || m.cols != 4) return;
            cv::Mat md;
            m.convertTo(md, CV_64F);
            cv::Matx44d p;
            for (int y = 0; y < 4; ++y)
                for (int x = 0; x < 4; ++x)
                    p(y, x) = md.at<double>(y, x);
            impl->appendPose(p);
        CV4D_CATCH
    }

    /// 平移分量 3x1 CV_64F
    virtual void __cdecl GetTranslation(OcvMat* dst)
    {
        if (!impl || !dst) return;
        CV4D_TRY
            cv::Mat t(3, 1, CV_64F);
            for (int i = 0; i < 3; ++i) t.at<double>(i, 0) = impl->pose(i, 3);
            dst->Native() = t;
        CV4D_CATCH
    }

    /// 旋转部分 3x3 CV_64F
    virtual void __cdecl GetRotation(OcvMat* dst)
    {
        if (!impl || !dst) return;
        CV4D_TRY
            cv::Mat r(3, 3, CV_64F);
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x)
                    r.at<double>(y, x) = impl->pose(y, x);
            dst->Native() = r;
        CV4D_CATCH
    }

    virtual void __cdecl Print()
    { CV4D_TRY if (impl) impl->printPose(); CV4D_CATCH }
};

CV4D_API OcvPose3D* __cdecl CreateOcvPose3D()
{ CV4D_TRY return new OcvPose3D(); CV4D_CATCH return nullptr; }

CV4D_API void __cdecl DestroyOcvPose3D(OcvPose3D* p) { if (p) p->DestroySelf(); }

//------------------------------------------------------------------------------
//  Pose3D 容器
//------------------------------------------------------------------------------
class OcvPose3DVector
{
public:
    std::vector<cv::ppf_match_3d::Pose3DPtr> v;

    void __cdecl DestroySelf() { delete this; }

    virtual int __cdecl GetCount() { return (int)v.size(); }

    virtual void __cdecl Clear() { v.clear(); }

    /// 把第 index 个位姿浅拷贝进 dst（dst 由 CreateOcvPose3D 创建）
    virtual void __cdecl GetAt(int index, OcvPose3D* dst)
    {
        if (!dst || index < 0 || index >= (int)v.size()) return;
        dst->impl = v[index];
    }

    virtual void __cdecl Add(OcvPose3D* src)
    {
        if (src && src->impl) v.push_back(src->impl);
    }
};

CV4D_API OcvPose3DVector* __cdecl CreateOcvPose3DVector()
{ CV4D_TRY return new OcvPose3DVector(); CV4D_CATCH return nullptr; }

CV4D_API void __cdecl DestroyOcvPose3DVector(OcvPose3DVector* p) { if (p) p->DestroySelf(); }

//------------------------------------------------------------------------------
//  PPF3DDetector：点对特征全局匹配
//------------------------------------------------------------------------------
class OcvPPF3DDetector
{
public:
    cv::ppf_match_3d::PPF3DDetector impl;

    OcvPPF3DDetector() {}
    OcvPPF3DDetector(double relSampling, double relDistance, double numAngles)
        : impl(relSampling, relDistance, numAngles) {}

    void __cdecl DestroySelf() { delete this; }

    /// model: Nx6 CV_32F（xyz + 法向）
    virtual void __cdecl TrainModel(OcvMat* model)
    {
        if (!model) return;
        CV4D_TRY impl.trainModel(M(model)); CV4D_CATCH
    }

    /// scene: Nx6 CV_32F；结果按投票数从高到低写入 results（会先清空）
    virtual void __cdecl Match(OcvMat* scene, OcvPose3DVector* results,
                               double relSceneSampleStep, double relSceneDistance)
    {
        if (!scene || !results) return;
        CV4D_TRY
            results->v.clear();
            impl.match(M(scene), results->v, relSceneSampleStep, relSceneDistance);
        CV4D_CATCH
    }

    virtual void __cdecl SetSearchParams(double positionThreshold,
                                         double rotationThreshold,
                                         bool useWeightedClustering)
    {
        CV4D_TRY impl.setSearchParams(positionThreshold, rotationThreshold, useWeightedClustering); CV4D_CATCH
    }
};

CV4D_API OcvPPF3DDetector* __cdecl CreateOcvPPF3DDetector(double relSamplingStep,
                                                          double relDistanceStep,
                                                          double numAngles)
{
    CV4D_TRY return new OcvPPF3DDetector(relSamplingStep, relDistanceStep, numAngles); CV4D_CATCH
    return nullptr;
}

/// 使用默认参数（0.025 / 0.05 / 30）的简化工厂
CV4D_API OcvPPF3DDetector* __cdecl CreateOcvPPF3DDetectorDefault()
{ CV4D_TRY return new OcvPPF3DDetector(); CV4D_CATCH return nullptr; }

CV4D_API void __cdecl DestroyOcvPPF3DDetector(OcvPPF3DDetector* p) { if (p) p->DestroySelf(); }

//------------------------------------------------------------------------------
//  ICP：迭代最近点精配准
//------------------------------------------------------------------------------
class OcvICP
{
public:
    cv::ppf_match_3d::ICP impl;

    OcvICP() {}
    OcvICP(int iterations, float tolerance, float rejectionScale, int numLevels)
        : impl(iterations, tolerance, rejectionScale, numLevels) {}

    void __cdecl DestroySelf() { delete this; }

    /// srcPC / dstPC: Nx6 CV_32F。返回 0 表示成功；pose 输出 4x4 CV_64F
    virtual int __cdecl RegisterModelToScene(OcvMat* srcPC, OcvMat* dstPC,
                                             double* residual, OcvMat* pose)
    {
        if (!srcPC || !dstPC) return -1;
        CV4D_TRY
            double res = 0.0;
            cv::Matx44d p;
            int rc = impl.registerModelToScene(M(srcPC), M(dstPC), res, p);
            if (residual) *residual = res;
            if (pose) pose->Native() = cv::Mat(p);
            return rc;
        CV4D_CATCH
        return -1;
    }

    /// 带初始位姿的批量版本：poses 既是输入也是输出
    virtual int __cdecl RegisterModelToSceneMulti(OcvMat* srcPC, OcvMat* dstPC,
                                                  OcvPose3DVector* poses)
    {
        if (!srcPC || !dstPC || !poses) return -1;
        CV4D_TRY
            return impl.registerModelToScene(M(srcPC), M(dstPC), poses->v);
        CV4D_CATCH
        return -1;
    }
};

CV4D_API OcvICP* __cdecl CreateOcvICP(int iterations, float tolerance,
                                      float rejectionScale, int numLevels)
{
    CV4D_TRY return new OcvICP(iterations, tolerance, rejectionScale, numLevels); CV4D_CATCH
    return nullptr;
}

/// 默认参数：iterations=250, tolerance=0.005, rejectionScale=2.5, numLevels=6
CV4D_API OcvICP* __cdecl CreateOcvICPDefault()
{ CV4D_TRY return new OcvICP(); CV4D_CATCH return nullptr; }

CV4D_API void __cdecl DestroyOcvICP(OcvICP* p) { if (p) p->DestroySelf(); }
