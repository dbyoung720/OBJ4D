//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_hfs.cpp   (模块: hfs 层次化分水岭分割)
//------------------------------------------------------------------------------
//  说明: HFS（Hierarchical Feature Selection）先 SLIC 超像素，再用 EGB 两阶段
//        合并，最终得到区域分割。构造函数固定宽高，之后只处理同尺寸图像。
//  典型用法:
//    seg := CreateOcvHfsSegment(h, w);
//    seg.PerformSegmentCpu(src, dst, True);   // dst: 索引图(CV_16U) 或 着色图
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/hfs.hpp>

using namespace cv4d;

class OcvHfsSegment
{
public:
    explicit OcvHfsSegment(const cv::Ptr<cv::hfs::HfsSegment>& p) : impl(p) {}

    cv::Ptr<cv::hfs::HfsSegment> impl;

    void __cdecl DestroySelf() { delete this; }

    // ---- 阶段二 / 三：EGB 合并参数 ----
    virtual void  __cdecl SetSegEgbThresholdI(float v)
    { CV4D_TRY if (impl) impl->setSegEgbThresholdI(v); CV4D_CATCH }
    virtual float __cdecl GetSegEgbThresholdI()
    { CV4D_TRY return impl ? impl->getSegEgbThresholdI() : 0.0f; CV4D_CATCH return 0.0f; }

    virtual void __cdecl SetMinRegionSizeI(int v)
    { CV4D_TRY if (impl) impl->setMinRegionSizeI(v); CV4D_CATCH }
    virtual int  __cdecl GetMinRegionSizeI()
    { CV4D_TRY return impl ? impl->getMinRegionSizeI() : 0; CV4D_CATCH return 0; }

    virtual void  __cdecl SetSegEgbThresholdII(float v)
    { CV4D_TRY if (impl) impl->setSegEgbThresholdII(v); CV4D_CATCH }
    virtual float __cdecl GetSegEgbThresholdII()
    { CV4D_TRY return impl ? impl->getSegEgbThresholdII() : 0.0f; CV4D_CATCH return 0.0f; }

    virtual void __cdecl SetMinRegionSizeII(int v)
    { CV4D_TRY if (impl) impl->setMinRegionSizeII(v); CV4D_CATCH }
    virtual int  __cdecl GetMinRegionSizeII()
    { CV4D_TRY return impl ? impl->getMinRegionSizeII() : 0; CV4D_CATCH return 0; }

    // ---- 阶段一：SLIC 参数 ----
    virtual void  __cdecl SetSpatialWeight(float v)
    { CV4D_TRY if (impl) impl->setSpatialWeight(v); CV4D_CATCH }
    virtual float __cdecl GetSpatialWeight()
    { CV4D_TRY return impl ? impl->getSpatialWeight() : 0.0f; CV4D_CATCH return 0.0f; }

    virtual void __cdecl SetSlicSpixelSize(int v)
    { CV4D_TRY if (impl) impl->setSlicSpixelSize(v); CV4D_CATCH }
    virtual int  __cdecl GetSlicSpixelSize()
    { CV4D_TRY return impl ? impl->getSlicSpixelSize() : 0; CV4D_CATCH return 0; }

    virtual void __cdecl SetNumSlicIter(int v)
    { CV4D_TRY if (impl) impl->setNumSlicIter(v); CV4D_CATCH }
    virtual int  __cdecl GetNumSlicIter()
    { CV4D_TRY return impl ? impl->getNumSlicIter() : 0; CV4D_CATCH return 0; }

    /// ifDraw=False：输出 CV_16U 区域索引图；ifDraw=True：输出与原图同类型的着色图
    virtual void __cdecl PerformSegmentGpu(OcvMat* src, OcvMat* dst, bool ifDraw)
    {
        if (!impl || !src || !dst) return;
        CV4D_TRY M(dst) = impl->performSegmentGpu(M(src), ifDraw); CV4D_CATCH
    }

    /// 仅作参考实现，速度远慢于 Gpu 版（内部仍为 CPU 计算）
    virtual void __cdecl PerformSegmentCpu(OcvMat* src, OcvMat* dst, bool ifDraw)
    {
        if (!impl || !src || !dst) return;
        CV4D_TRY M(dst) = impl->performSegmentCpu(M(src), ifDraw); CV4D_CATCH
    }
};

CV4D_API void __cdecl DestroyOcvHfsSegment(OcvHfsSegment* p) { if (p) p->DestroySelf(); }

CV4D_API OcvHfsSegment* __cdecl CreateOcvHfsSegment(
    int height, int width,
    float segEgbThresholdI, int minRegionSizeI,
    float segEgbThresholdII, int minRegionSizeII,
    float spatialWeight, int slicSpixelSize, int numSlicIter)
{
    CV4D_TRY
        return new OcvHfsSegment(cv::hfs::HfsSegment::create(
            height, width, segEgbThresholdI, minRegionSizeI,
            segEgbThresholdII, minRegionSizeII,
            spatialWeight, slicSpixelSize, numSlicIter));
    CV4D_CATCH
    return nullptr;
}

/// 使用全部默认参数（0.08/100/0.28/200/0.6/8/5）的简化工厂
CV4D_API OcvHfsSegment* __cdecl CreateOcvHfsSegmentDefault(int height, int width)
{
    CV4D_TRY return new OcvHfsSegment(cv::hfs::HfsSegment::create(height, width)); CV4D_CATCH
    return nullptr;
}
