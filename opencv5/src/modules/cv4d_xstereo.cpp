//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_xstereo.cpp   (模块: xstereo 准稠密立体匹配)
//------------------------------------------------------------------------------
//  说明: QuasiDenseStereo 先用 Shi-Tomasi 特征 + LK 光流得到稀疏种子，
//        再用 ZNCC 向邻域传播成准稠密对应点，最后转成视差图。
//        实测（本 SDK 构建）：视差图均值与真实位移完全吻合，getMatch 正确。
//
//  !! 本构建中 **不要** 使用 xstereo 的 census 系列自由函数
//     (cv::stereo::censusTransform / symetricCensusTransform /
//      modifiedCensusTransform / starCensusTransform)：
//     实测它们的输出 Mat 既不会自动 create，而且多数 (type, kernelSize)
//     组合会触发 0xC0000409(STATUS_STACK_BUFFER_OVERRUN) 直接崩溃进程。
//     仅 (type=0|1, k=3|5) 且调用方 **预先分配好 CV_8UC1 输出** 时才不崩。
//     同理 StereoBinaryBM / StereoBinarySGBM 内部要用同一套描述子，
//     一经 compute 也会崩溃。因此本模块只导出 QuasiDenseStereo。
//
//  典型用法:
//    q := CreateOcvQuasiDenseStereo(320, 240, nil);
//    q.Process(left, right);     // 同尺寸 CV_8UC1
//    q.GetDisparity(disp);       // CV_32F，越大越近
//    q.GetMatch(x, y, @pt);      // 左图点 (x,y) 在右图的对应点
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/xstereo.hpp>

using namespace cv4d;

class OcvQuasiDenseStereo
{
public:
    cv::Ptr<cv::stereo::QuasiDenseStereo> impl;

    explicit OcvQuasiDenseStereo(const cv::Ptr<cv::stereo::QuasiDenseStereo>& q) : impl(q) {}

    void __cdecl DestroySelf() { delete this; }

    /// 主流程：先稀疏种子，再稠密传播
    virtual void __cdecl Process(OcvMat* left, OcvMat* right)
    {
        if (!impl || !left || !right) return;
        CV4D_TRY impl->process(M(left), M(right)); CV4D_CATCH
    }

    /// 左图 (x,y) 在右图的对应点；无匹配时返回 (0,0)
    virtual void __cdecl GetMatch(int x, int y, OcvPoint2f* dst)
    {
        if (!impl || !dst) return;
        CV4D_TRY *dst = From(impl->getMatch(x, y)); CV4D_CATCH
    }

    /// 由匹配点生成的视差图（CV_32F，越大越近）
    virtual void __cdecl GetDisparity(OcvMat* dst)
    {
        if (!impl || !dst) return;
        CV4D_TRY M(dst) = impl->getDisparity(); CV4D_CATCH
    }

    /// 读参数文件；返回 1 成功 / 0 使用默认参数 / -1 文件无效
    virtual int __cdecl LoadParameters(const char* filepath)
    {
        if (!impl) return -1;
        CV4D_TRY return impl->loadParameters(filepath ? filepath : ""); CV4D_CATCH
        return -1;
    }

    virtual int __cdecl SaveParameters(const char* filepath)
    {
        if (!impl) return -1;
        CV4D_TRY return impl->saveParameters(filepath ? filepath : ""); CV4D_CATCH
        return -1;
    }

    /// 常用参数（其余用参数文件调）：相关窗口、相似度阈值、LK 模板大小
    virtual void __cdecl SetCorrWindowSize(int wx, int wy)
    {
        if (!impl) return;
        impl->Param.corrWinSizeX = wx;
        impl->Param.corrWinSizeY = wy;
    }
    virtual void __cdecl GetCorrWindowSize(int* wx, int* wy)
    {
        if (!impl) return;
        if (wx) *wx = impl->Param.corrWinSizeX;
        if (wy) *wy = impl->Param.corrWinSizeY;
    }

    virtual void __cdecl SetCorrelationThreshold(float v)
    { if (impl) impl->Param.correlationThreshold = v; }
    virtual float __cdecl GetCorrelationThreshold()
    { return impl ? impl->Param.correlationThreshold : 0.0f; }

    virtual void __cdecl SetTextureThreshold(float v)
    { if (impl) impl->Param.textrureThreshold = v; }
    virtual float __cdecl GetTextureThreshold()
    { return impl ? impl->Param.textrureThreshold : 0.0f; }

    virtual void __cdecl SetLkTemplateSize(int v)
    { if (impl) impl->Param.lkTemplateSize = v; }
    virtual int __cdecl GetLkTemplateSize()
    { return impl ? impl->Param.lkTemplateSize : 0; }
};

/// 稀疏种子 + ZNCC 传播，产准稠密视差；输入必须是同尺寸 CV_8UC1
CV4D_API void __cdecl DestroyOcvQuasiDenseStereo(OcvQuasiDenseStereo* p) { if (p) p->DestroySelf(); }

/// paramFilepath 可传 nil 用默认参数
CV4D_API OcvQuasiDenseStereo* __cdecl CreateOcvQuasiDenseStereo(int width, int height,
                                                                const char* paramFilepath)
{
    CV4D_TRY
        return new OcvQuasiDenseStereo(cv::stereo::QuasiDenseStereo::create(
            cv::Size(width, height), paramFilepath ? paramFilepath : ""));
    CV4D_CATCH
    return nullptr;
}
