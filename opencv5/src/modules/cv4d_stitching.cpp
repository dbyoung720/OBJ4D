//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_stitching.cpp   (模块: stitching —— 图像拼接)
//------------------------------------------------------------------------------
//  包含：
//    · OcvStitcher        完整 Stitcher（PANORAMA / SCANS 两种模式）
//    · 相机参数输出         focal / aspect / ppx / ppy / R / t
//    · Stitching_Create    工厂
//
//  典型流程：
//    st := CreateOcvStitcher(STITCHER_PANORAMA);
//    st.SetRegistrationResol(0.6);
//    if st.Stitch(imgs, pano) = STITCHER_OK then ...
//==============================================================================
#include "../common/ocv_common.h"

#include <opencv2/stitching.hpp>
#include <opencv2/stitching/detail/camera.hpp>

#include <vector>

using namespace cv4d;

namespace cv4d
{

//==============================================================================
//  Stitcher
//==============================================================================
class OcvStitcher
{
public:
    OcvStitcher(const cv::Ptr<cv::Stitcher>& s) : p(s) {}

    void __cdecl DestroySelf() { delete this; }

    // ---- 分辨率 / 阈值参数 ----
    virtual double __cdecl GetRegistrationResol()
    {
        CV4D_TRY return p->registrationResol(); CV4D_CATCH return 0;
    }
    virtual void __cdecl SetRegistrationResol(double v)
    {
        CV4D_TRY p->setRegistrationResol(v); CV4D_CATCH
    }
    virtual double __cdecl GetSeamEstimationResol()
    {
        CV4D_TRY return p->seamEstimationResol(); CV4D_CATCH return 0;
    }
    virtual void __cdecl SetSeamEstimationResol(double v)
    {
        CV4D_TRY p->setSeamEstimationResol(v); CV4D_CATCH
    }
    virtual double __cdecl GetCompositingResol()
    {
        CV4D_TRY return p->compositingResol(); CV4D_CATCH return 0;
    }
    virtual void __cdecl SetCompositingResol(double v)
    {
        CV4D_TRY p->setCompositingResol(v); CV4D_CATCH
    }
    virtual double __cdecl GetPanoConfidenceThresh()
    {
        CV4D_TRY return p->panoConfidenceThresh(); CV4D_CATCH return 0;
    }
    virtual void __cdecl SetPanoConfidenceThresh(double v)
    {
        CV4D_TRY p->setPanoConfidenceThresh(v); CV4D_CATCH
    }

    /// 非 0 开、0 关
    virtual int __cdecl GetWaveCorrection()
    {
        CV4D_TRY return p->waveCorrection() ? 1 : 0; CV4D_CATCH return 0;
    }
    virtual void __cdecl SetWaveCorrection(int v)
    {
        CV4D_TRY p->setWaveCorrection(v != 0); CV4D_CATCH
    }

    /// INTER_LINEAR(1) / INTER_NEAREST(0) / INTER_CUBIC(2) …
    virtual int __cdecl GetInterpolationFlags()
    {
        CV4D_TRY return (int)p->interpolationFlags(); CV4D_CATCH return 0;
    }
    virtual void __cdecl SetInterpolationFlags(int v)
    {
        CV4D_TRY p->setInterpolationFlags((cv::InterpolationFlags)v); CV4D_CATCH
    }

    // ---- 三段式流程 ----
    /// masks 可为 nil（无掩膜）。返回 STITCHER_OK(0) / ERR_*(1..5)
    virtual int __cdecl EstimateTransform(OcvMatVector* images, OcvMatVector* masks)
    {
        if (!images) return cv::Stitcher::ERR_NEED_MORE_IMGS;
        CV4D_TRY
            std::vector<cv::Mat> imgs = ToVec(images);
            if (masks && !masks->v.empty())
            {
                std::vector<cv::Mat> ms = ToVec(masks);
                return (int)p->estimateTransform(imgs, ms);
            }
            return (int)p->estimateTransform(imgs);
        CV4D_CATCH
        return cv::Stitcher::ERR_CAMERA_PARAMS_ADJUST_FAIL;
    }

    /// 用上一次 estimateTransform 的结果合成全景
    virtual int __cdecl ComposePanorama(OcvMat* pano)
    {
        if (!pano) return cv::Stitcher::ERR_NEED_MORE_IMGS;
        CV4D_TRY
            cv::Mat out;
            int st = (int)p->composePanorama(out);
            if (!out.empty()) M(pano) = out;
            return st;
        CV4D_CATCH
        return cv::Stitcher::ERR_CAMERA_PARAMS_ADJUST_FAIL;
    }

    /// 一步完成（估计 + 合成）
    virtual int __cdecl Stitch(OcvMatVector* images, OcvMat* pano)
    {
        if (!images || !pano) return cv::Stitcher::ERR_NEED_MORE_IMGS;
        CV4D_TRY
            cv::Mat out;
            int st = (int)p->stitch(ToVec(images), out);
            if (!out.empty()) M(pano) = out;
            return st;
        CV4D_CATCH
        return cv::Stitcher::ERR_CAMERA_PARAMS_ADJUST_FAIL;
    }

    /// 带掩膜的一步完成
    virtual int __cdecl StitchWithMasks(OcvMatVector* images, OcvMatVector* masks, OcvMat* pano)
    {
        if (!images || !pano) return cv::Stitcher::ERR_NEED_MORE_IMGS;
        CV4D_TRY
            cv::Mat out;
            std::vector<cv::Mat> imgs = ToVec(images);
            int st;
            if (masks && !masks->v.empty())
                st = (int)p->stitch(imgs, ToVec(masks), out);
            else
                st = (int)p->stitch(imgs, out);
            if (!out.empty()) M(pano) = out;
            return st;
        CV4D_CATCH
        return cv::Stitcher::ERR_CAMERA_PARAMS_ADJUST_FAIL;
    }

    // ---- 结果查询 ----
    /// 图像分组（同一全景的图片编号）
    virtual int __cdecl GetComponents(OcvIntVector* dst)
    {
        if (!dst) return 0;
        CV4D_TRY
            std::vector<int> c = p->component();
            dst->v.clear();
            dst->v.insert(dst->v.end(), c.begin(), c.end());
            return (int)c.size();
        CV4D_CATCH
        return -1;
    }

    /// 工作分辨率缩放比
    virtual double __cdecl GetWorkScale()
    {
        CV4D_TRY return p->workScale(); CV4D_CATCH return 0;
    }

    virtual int __cdecl GetCameraCount()
    {
        CV4D_TRY return (int)p->cameras().size(); CV4D_CATCH return 0;
    }

    virtual double __cdecl GetCameraFocal(int index)
    {
        CV4D_TRY return Cam(index).focal; CV4D_CATCH return 0;
    }
    virtual double __cdecl GetCameraAspect(int index)
    {
        CV4D_TRY return Cam(index).aspect; CV4D_CATCH return 0;
    }
    virtual double __cdecl GetCameraPPX(int index)
    {
        CV4D_TRY return Cam(index).ppx; CV4D_CATCH return 0;
    }
    virtual double __cdecl GetCameraPPY(int index)
    {
        CV4D_TRY return Cam(index).ppy; CV4D_CATCH return 0;
    }
    /// R：3x3 CV_64F 旋转矩阵
    virtual void __cdecl GetCameraR(int index, OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY M(dst) = Cam(index).R.clone(); CV4D_CATCH
    }
    /// t：3x1 CV_64F 平移向量
    virtual void __cdecl GetCameraT(int index, OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY M(dst) = Cam(index).t.clone(); CV4D_CATCH
    }
    /// 3x3 内参矩阵 K
    virtual void __cdecl GetCameraK(int index, OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY M(dst) = Cam(index).K(); CV4D_CATCH
    }

    cv::Ptr<cv::Stitcher> p;

private:
    static std::vector<cv::Mat> ToVec(OcvMatVector* src)
    {
        std::vector<cv::Mat> r;
        if (!src) return r;
        r.reserve(src->v.size());
        for (size_t i = 0; i < src->v.size(); ++i)
            if (src->v[i]) r.push_back(src->v[i]->Native());
        return r;
    }

    cv::detail::CameraParams& Cam(int index)
    {
        static thread_local cv::detail::CameraParams dummy;
        std::vector<cv::detail::CameraParams> cams = p->cameras();
        if (index < 0 || index >= (int)cams.size()) return dummy;
        dummy = cams[index];
        return dummy;
    }
};

} // namespace cv4d

//==============================================================================
//  工厂 / 销毁
//==============================================================================

/// mode: STITCHER_PANORAMA(0) / STITCHER_SCANS(1)
CV4D_API OcvStitcher* __cdecl CreateOcvStitcher(int mode)
{
    CV4D_TRY
        cv::Ptr<cv::Stitcher> s = cv::Stitcher::create((cv::Stitcher::Mode)mode);
        if (s.empty()) return nullptr;
        return new OcvStitcher(s);
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvStitcher(OcvStitcher* p)
{
    if (p) p->DestroySelf();
}
