//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_ptcloud.cpp   (模块: ptcloud 三维点云 / RGBD 里程计)
//------------------------------------------------------------------------------
//  说明: OpenCV 5 新增的 3D 模块，包含三块：
//          RgbdNormals —— 由深度图算法向（4 种方法）
//          Odometry    —— 深度/RGBD 里程计，输出 4x4 位姿
//          Volume      —— TSDF / HashTSDF 体素融合 + raycast 出点云
//        深度图单位是毫米（CV_16U 或 CV_32F），内参放在 Settings 里。
//  典型用法:
//    st := CreateOcvOdometrySettings;
//    st.SetCameraMatrix(K);
//    od := CreateOcvOdometry(0, st);          // 0 = 仅深度
//    od.ComputeDepth(d1, d2, Rt);
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/ptcloud.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
//  RgbdNormals
//------------------------------------------------------------------------------
class OcvRgbdNormals
{
public:
    cv::Ptr<cv::RgbdNormals> impl;

    explicit OcvRgbdNormals(const cv::Ptr<cv::RgbdNormals>& p) : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    /// points: rows x cols x 3 的 CV_32F 点图；normals 输出同尺寸
    virtual void __cdecl Apply(OcvMat* points, OcvMat* normals)
    {
        if (!impl || !points || !normals) return;
        CV4D_TRY impl->apply(M(points), M(normals)); CV4D_CATCH
    }

    virtual void __cdecl Cache()
    { CV4D_TRY if (impl) impl->cache(); CV4D_CATCH }

    virtual int __cdecl GetRows()
    { CV4D_TRY return impl ? impl->getRows() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetRows(int v)
    { CV4D_TRY if (impl) impl->setRows(v); CV4D_CATCH }

    virtual int __cdecl GetCols()
    { CV4D_TRY return impl ? impl->getCols() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetCols(int v)
    { CV4D_TRY if (impl) impl->setCols(v); CV4D_CATCH }

    virtual int __cdecl GetWindowSize()
    { CV4D_TRY return impl ? impl->getWindowSize() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetWindowSize(int v)
    { CV4D_TRY if (impl) impl->setWindowSize(v); CV4D_CATCH }

    virtual void __cdecl GetK(OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY impl->getK(M(dst)); CV4D_CATCH
    }
    virtual void __cdecl SetK(OcvMat* K)
    {
        if (!K) return;
        CV4D_TRY if (impl) impl->setK(M(K)); CV4D_CATCH
    }

    /// 0=FALS 1=LINEMOD 2=SRI 3=CROSS_PRODUCT
    virtual int __cdecl GetMethod()
    {
        CV4D_TRY return impl ? (int)impl->getMethod() : 0; CV4D_CATCH return 0;
    }
};

CV4D_API void __cdecl DestroyOcvRgbdNormals(OcvRgbdNormals* p) { if (p) p->DestroySelf(); }

CV4D_API OcvRgbdNormals* __cdecl CreateOcvRgbdNormals(int rows, int cols, int depth,
                                                      OcvMat* K, int windowSize,
                                                      float diffThreshold, int method)
{
    CV4D_TRY
        // 注意 cv::RgbdNormals::create 的签名里 window_size 之后还有一个
        // float diff_threshold，method 排在它后面；漏掉这个参数会让 method 被
        // 当成 diff_threshold 吃掉（结果永远走 FALS）。
        return new OcvRgbdNormals(cv::RgbdNormals::create(
            rows, cols, depth, K ? cv::_InputArray(M(K)) : cv::noArray(), windowSize,
            diffThreshold, (cv::RgbdNormals::RgbdNormalsMethod)method));
    CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
//  OdometrySettings
//------------------------------------------------------------------------------
class OcvOdometrySettings
{
public:
    cv::OdometrySettings impl;

    OcvOdometrySettings() {}

    void __cdecl DestroySelf() { delete this; }

    /// 3x3 相机内参
    virtual void __cdecl SetCameraMatrix(OcvMat* K)
    {
        if (!K) return;
        CV4D_TRY impl.setCameraMatrix(M(K)); CV4D_CATCH
    }
    virtual void __cdecl GetCameraMatrix(OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY impl.getCameraMatrix(M(dst)); CV4D_CATCH
    }

    /// 金字塔各层迭代次数，例如 [20,10,5]
    virtual void __cdecl SetIterCounts(OcvMat* v)
    {
        if (!v) return;
        CV4D_TRY impl.setIterCounts(M(v)); CV4D_CATCH
    }

    virtual void  __cdecl SetMinDepth(float v)      { impl.setMinDepth(v); }
    virtual float __cdecl GetMinDepth()             { return impl.getMinDepth(); }
    virtual void  __cdecl SetMaxDepth(float v)      { impl.setMaxDepth(v); }
    virtual float __cdecl GetMaxDepth()             { return impl.getMaxDepth(); }
    virtual void  __cdecl SetMaxDepthDiff(float v)  { impl.setMaxDepthDiff(v); }
    virtual float __cdecl GetMaxDepthDiff()         { return impl.getMaxDepthDiff(); }
    virtual void  __cdecl SetMaxPointsPart(float v) { impl.setMaxPointsPart(v); }
    virtual float __cdecl GetMaxPointsPart()        { return impl.getMaxPointsPart(); }

    virtual void __cdecl SetNormalWinSize(int v)    { impl.setNormalWinSize(v); }
    virtual int  __cdecl GetNormalWinSize()         { return impl.getNormalWinSize(); }
    virtual void __cdecl SetNormalMethod(int v)
    { impl.setNormalMethod((cv::RgbdNormals::RgbdNormalsMethod)v); }
    virtual int  __cdecl GetNormalMethod()
    { return (int)impl.getNormalMethod(); }

    virtual void  __cdecl SetAngleThreshold(float v)  { impl.setAngleThreshold(v); }
    virtual float __cdecl GetAngleThreshold()         { return impl.getAngleThreshold(); }
    virtual void  __cdecl SetMaxTranslation(float v)  { impl.setMaxTranslation(v); }
    virtual float __cdecl GetMaxTranslation()         { return impl.getMaxTranslation(); }
    virtual void  __cdecl SetMaxRotation(float v)     { impl.setMaxRotation(v); }
    virtual float __cdecl GetMaxRotation()            { return impl.getMaxRotation(); }
};

CV4D_API OcvOdometrySettings* __cdecl CreateOcvOdometrySettings()
{ CV4D_TRY return new OcvOdometrySettings(); CV4D_CATCH return nullptr; }

CV4D_API void __cdecl DestroyOcvOdometrySettings(OcvOdometrySettings* p) { if (p) p->DestroySelf(); }

//------------------------------------------------------------------------------
//  Odometry
//------------------------------------------------------------------------------
class OcvOdometry
{
public:
    cv::Odometry impl;

    OcvOdometry() {}
    explicit OcvOdometry(int otype) : impl((cv::OdometryType)otype) {}
    OcvOdometry(int otype, const cv::OdometrySettings& st, int algtype)
        : impl((cv::OdometryType)otype, st, (cv::OdometryAlgoType)algtype) {}

    void __cdecl DestroySelf() { delete this; }

    /// 仅深度：srcDepth/dstDepth 为 CV_16U 或 CV_32F 毫米深度图；Rt 输出 4x4
    virtual int __cdecl ComputeDepth(OcvMat* srcDepth, OcvMat* dstDepth, OcvMat* Rt)
    {
        if (!srcDepth || !dstDepth || !Rt) return 0;
        CV4D_TRY
            cv::Mat rt;
            bool ok = impl.compute(M(srcDepth), M(dstDepth), rt);
            M(Rt) = rt;
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    /// 深度 + 彩色（RGB_DEPTH 模式）
    virtual int __cdecl ComputeRGBD(OcvMat* srcDepth, OcvMat* srcRGB,
                                    OcvMat* dstDepth, OcvMat* dstRGB, OcvMat* Rt)
    {
        if (!srcDepth || !srcRGB || !dstDepth || !dstRGB || !Rt) return 0;
        CV4D_TRY
            cv::Mat rt;
            bool ok = impl.compute(M(srcDepth), M(srcRGB), M(dstDepth), M(dstRGB), rt);
            M(Rt) = rt;
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    /// 内部使用的法向计算器（可进一步调参）
    virtual void __cdecl GetNormalsComputer(OcvRgbdNormals* dst)
    {
        if (!dst) return;
        CV4D_TRY dst->impl = impl.getNormalsComputer(); CV4D_CATCH
    }
};

CV4D_API void __cdecl DestroyOcvOdometry(OcvOdometry* p) { if (p) p->DestroySelf(); }

/// otype: 0=仅深度 1=仅RGB 2=深度+RGB；algtype: 0=COMMON 1=FAST
/// settings 必须给出相机内参，否则 compute 会抛异常
CV4D_API OcvOdometry* __cdecl CreateOcvOdometry(int otype, OcvOdometrySettings* settings, int algtype)
{
    CV4D_TRY
        if (!settings) return nullptr;
        return new OcvOdometry(otype, settings->impl, algtype);
    CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
//  VolumeSettings / Volume（TSDF 体素融合）
//------------------------------------------------------------------------------
class OcvVolumeSettings
{
public:
    cv::VolumeSettings impl;
    /// 记住类型：cv::VolumeSettings 没有该 getter，创建 Volume 时要传回去
    int vtype;

    explicit OcvVolumeSettings(int volumeType)
        : impl((cv::VolumeType)volumeType), vtype(volumeType) {}

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl SetIntegrateWidth(int v)  { impl.setIntegrateWidth(v); }
    virtual int  __cdecl GetIntegrateWidth()       { return impl.getIntegrateWidth(); }
    virtual void __cdecl SetIntegrateHeight(int v) { impl.setIntegrateHeight(v); }
    virtual int  __cdecl GetIntegrateHeight()      { return impl.getIntegrateHeight(); }
    virtual void __cdecl SetRaycastWidth(int v)    { impl.setRaycastWidth(v); }
    virtual int  __cdecl GetRaycastWidth()         { return impl.getRaycastWidth(); }
    virtual void __cdecl SetRaycastHeight(int v)   { impl.setRaycastHeight(v); }
    virtual int  __cdecl GetRaycastHeight()        { return impl.getRaycastHeight(); }

    /// 深度图缩放因子（毫米 -> 米时一般取 1/1000）
    virtual void  __cdecl SetDepthFactor(float v)  { impl.setDepthFactor(v); }
    virtual float __cdecl GetDepthFactor()         { return impl.getDepthFactor(); }
    virtual void  __cdecl SetVoxelSize(float v)    { impl.setVoxelSize(v); }
    virtual float __cdecl GetVoxelSize()           { return impl.getVoxelSize(); }
    /// TSDF 截断距离，一般取 4*voxelSize
    virtual void  __cdecl SetTsdfTruncateDistance(float v) { impl.setTsdfTruncateDistance(v); }
    virtual float __cdecl GetTsdfTruncateDistance()        { return impl.getTsdfTruncateDistance(); }
    virtual void  __cdecl SetMaxDepth(float v)     { impl.setMaxDepth(v); }
    virtual float __cdecl GetMaxDepth()            { return impl.getMaxDepth(); }
    virtual void  __cdecl SetMaxWeight(int v)      { impl.setMaxWeight(v); }
    virtual int   __cdecl GetMaxWeight()           { return impl.getMaxWeight(); }
    virtual void  __cdecl SetRaycastStepFactor(float v) { impl.setRaycastStepFactor(v); }
    virtual float __cdecl GetRaycastStepFactor()        { return impl.getRaycastStepFactor(); }

    /// 体素分辨率，3x1 CV_32S，例如 [256,256,256]
    virtual void __cdecl SetVolumeResolution(OcvMat* v)
    {
        if (!v) return;
        CV4D_TRY impl.setVolumeResolution(M(v)); CV4D_CATCH
    }
    virtual void __cdecl GetVolumeResolution(OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY impl.getVolumeResolution(M(dst)); CV4D_CATCH
    }

    virtual void __cdecl SetVolumePose(OcvMat* v)
    {
        if (!v) return;
        CV4D_TRY impl.setVolumePose(M(v)); CV4D_CATCH
    }
    virtual void __cdecl GetVolumePose(OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY impl.getVolumePose(M(dst)); CV4D_CATCH
    }

    virtual void __cdecl SetCameraIntegrateIntrinsics(OcvMat* v)
    {
        if (!v) return;
        CV4D_TRY impl.setCameraIntegrateIntrinsics(M(v)); CV4D_CATCH
    }
    virtual void __cdecl SetCameraRaycastIntrinsics(OcvMat* v)
    {
        if (!v) return;
        CV4D_TRY impl.setCameraRaycastIntrinsics(M(v)); CV4D_CATCH
    }
};

CV4D_API OcvVolumeSettings* __cdecl CreateOcvVolumeSettings(int volumeType)
{
    CV4D_TRY return new OcvVolumeSettings(volumeType); CV4D_CATCH
    return nullptr;
}
CV4D_API void __cdecl DestroyOcvVolumeSettings(OcvVolumeSettings* p) { if (p) p->DestroySelf(); }

class OcvVolume
{
public:
    cv::Volume impl;

    explicit OcvVolume(int volumeType, const cv::VolumeSettings& st)
        : impl((cv::VolumeType)volumeType, st) {}

    void __cdecl DestroySelf() { delete this; }

    /// depth 单通道；pose 为 4x4 相机位姿
    virtual void __cdecl IntegrateDepth(OcvMat* depth, OcvMat* pose)
    {
        if (!depth || !pose) return;
        CV4D_TRY impl.integrate(M(depth), M(pose)); CV4D_CATCH
    }

    virtual void __cdecl IntegrateDepthColor(OcvMat* depth, OcvMat* color, OcvMat* pose)
    {
        if (!depth || !color || !pose) return;
        CV4D_TRY impl.integrate(M(depth), M(color), M(pose)); CV4D_CATCH
    }

    /// 用相机位姿把体积投影成点云（points: HxWx3 CV_32F，normals 同尺寸）
    virtual void __cdecl Raycast(OcvMat* cameraPose, OcvMat* points, OcvMat* normals)
    {
        if (!cameraPose || !points || !normals) return;
        CV4D_TRY impl.raycast(M(cameraPose), M(points), M(normals)); CV4D_CATCH
    }

    virtual void __cdecl RaycastColor(OcvMat* cameraPose, OcvMat* points,
                                      OcvMat* normals, OcvMat* colors)
    {
        if (!cameraPose || !points || !normals || !colors) return;
        CV4D_TRY impl.raycast(M(cameraPose), M(points), M(normals), M(colors)); CV4D_CATCH
    }

    /// 把体积里全部点/法向导出（Nx3 列表形式）
    virtual void __cdecl FetchPointsNormals(OcvMat* points, OcvMat* normals)
    {
        if (!points || !normals) return;
        CV4D_TRY impl.fetchPointsNormals(M(points), M(normals)); CV4D_CATCH
    }

    virtual void __cdecl FetchPointsNormalsColors(OcvMat* points, OcvMat* normals, OcvMat* colors)
    {
        if (!points || !normals || !colors) return;
        CV4D_TRY impl.fetchPointsNormalsColors(M(points), M(normals), M(colors)); CV4D_CATCH
    }

    virtual void __cdecl Reset()
    { CV4D_TRY impl.reset(); CV4D_CATCH }

    virtual int __cdecl GetVisibleBlocks()
    { CV4D_TRY return impl.getVisibleBlocks(); CV4D_CATCH return 0; }

    virtual double __cdecl GetTotalVolumeUnits()
    { CV4D_TRY return (double)impl.getTotalVolumeUnits(); CV4D_CATCH return 0.0; }
};

CV4D_API void __cdecl DestroyOcvVolume(OcvVolume* p) { if (p) p->DestroySelf(); }

CV4D_API OcvVolume* __cdecl CreateOcvVolume(OcvVolumeSettings* settings)
{
    CV4D_TRY
        if (!settings) return nullptr;
        return new OcvVolume(settings->vtype, settings->impl);
    CV4D_CATCH
    return nullptr;
}
