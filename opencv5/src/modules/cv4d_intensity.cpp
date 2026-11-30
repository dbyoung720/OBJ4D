//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_intensity.cpp   (模块: intensity_transform 亮度变换)
//------------------------------------------------------------------------------
//  内容: 对数变换、伽马校正、自动缩放、对比度拉伸、BIMEF 低照度增强。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/intensity_transform.hpp>

using namespace cv4d;

/// BIMEF 低照度图像增强

/// BIMEF 完整参数版（带曝光比 k）

//==============================================================================
//  OcvIntensity : Intensity 模块的纯函数集合
//    Delphi 端 OcvIntensity 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvIntensity
{
public:
    virtual void __cdecl LogTransform(OcvMat* input, OcvMat* output)
    {
        if (!input || !output) return;
        CV4D_TRY cv::intensity_transform::logTransform(M(input), M(output)); CV4D_CATCH
    }
    virtual void __cdecl GammaCorrection(OcvMat* input, OcvMat* output, double gamma)
    {
        if (!input || !output) return;
        CV4D_TRY cv::intensity_transform::gammaCorrection(M(input), M(output), (float)gamma); CV4D_CATCH
    }
    virtual void __cdecl Autoscaling(OcvMat* input, OcvMat* output)
    {
        if (!input || !output) return;
        CV4D_TRY cv::intensity_transform::autoscaling(M(input), M(output)); CV4D_CATCH
    }
    virtual void __cdecl ContrastStretching(OcvMat* input, OcvMat* output,
                                                   int r1, int s1, int r2, int s2
    )
    {
        if (!input || !output) return;
        CV4D_TRY cv::intensity_transform::contrastStretching(M(input), M(output), r1, s1, r2, s2); CV4D_CATCH
    }
    virtual void __cdecl BIMEF(OcvMat* input, OcvMat* output,
                                      double mu, double a, double b
    )
    {
        if (!input || !output) return;
        CV4D_TRY
            cv::intensity_transform::BIMEF(M(input), M(output), (float)mu, (float)a, (float)b);
        CV4D_CATCH
    }
    virtual void __cdecl BIMEF2(OcvMat* input, OcvMat* output,
                                       double k, double mu, double a, double b
    )
    {
        if (!input || !output) return;
        CV4D_TRY
            cv::intensity_transform::BIMEF(M(input), M(output), (float)k, (float)mu,
                                           (float)a, (float)b);
        CV4D_CATCH
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvIntensity* __cdecl CreateOcvIntensity()
{
    static OcvIntensity* inst = new OcvIntensity();
    return inst;
}

// OcvIntensity 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvIntensity(OcvIntensity* p)
{
    (void)p;
}
