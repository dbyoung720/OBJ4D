//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_photo.cpp   (模块: photo 计算摄影)
//  内容: 去噪、修复、无缝克隆、图像增强、风格化
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/photo.hpp>

using namespace cv4d;

/// flags: INPAINT_NS / INPAINT_TELEA

/// 无缝克隆（泊松融合），p 为 src 在 dst 中的左上角位置

/// flags: RECURS_FILTER(1) / NORMCONV_FILTER(2)

//==============================================================================
//  OcvPhoto : Photo 模块的纯函数集合
//    Delphi 端 OcvPhoto 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvPhoto
{
public:
    virtual void __cdecl FastNlMeansDenoising(OcvMat* src, OcvMat* dst, double h,
                                                 int templateWindowSize, int searchWindowSize
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::fastNlMeansDenoising(M(src), M(dst), (float)h, templateWindowSize, searchWindowSize);
        CV4D_CATCH
    }
    virtual void __cdecl FastNlMeansDenoisingColored(OcvMat* src, OcvMat* dst, double h, double hColor,
                                                        int templateWindowSize, int searchWindowSize
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::fastNlMeansDenoisingColored(M(src), M(dst), (float)h, (float)hColor,
                                            templateWindowSize, searchWindowSize);
        CV4D_CATCH
    }
    virtual void __cdecl Inpaint(OcvMat* src, OcvMat* mask, OcvMat* dst,
                                    double inpaintRadius, int flags
    )
    {
        if (!src || !mask || !dst) return;
        CV4D_TRY cv::inpaint(M(src), M(mask), M(dst), inpaintRadius, flags); CV4D_CATCH
    }
    virtual void __cdecl DenoiseTVL1(OcvMatVector* observations, OcvMat* result,
                                        double lambda, int niters
    )
    {
        if (!observations || !result) return;
        CV4D_TRY
            std::vector<cv::Mat> v;
            for (size_t i = 0; i < observations->v.size(); ++i) v.push_back(observations->v[i]->Native());
            cv::denoise_TVL1(v, M(result), lambda, niters);
        CV4D_CATCH
    }
    virtual void __cdecl SeamlessClone(OcvMat* src, OcvMat* dst, OcvMat* mask,
                                          int cx, int cy, OcvMat* blend, int flags
    )
    {
        if (!src || !dst || !mask || !blend) return;
        CV4D_TRY
            cv::seamlessClone(M(src), M(dst), M(mask), cv::Point(cx, cy), M(blend), flags);
        CV4D_CATCH
    }
    virtual void __cdecl ColorChange(OcvMat* src, OcvMat* mask, OcvMat* dst,
                                        double redMul, double greenMul, double blueMul
    )
    {
        if (!src || !mask || !dst) return;
        CV4D_TRY
            cv::colorChange(M(src), M(mask), M(dst), (float)redMul, (float)greenMul, (float)blueMul);
        CV4D_CATCH
    }
    virtual void __cdecl IlluminationChange(OcvMat* src, OcvMat* mask, OcvMat* dst,
                                               double alpha, double beta
    )
    {
        if (!src || !mask || !dst) return;
        CV4D_TRY
            cv::illuminationChange(M(src), M(mask), M(dst), (float)alpha, (float)beta);
        CV4D_CATCH
    }
    virtual void __cdecl TextureFlattening(OcvMat* src, OcvMat* mask, OcvMat* dst,
                                              double lowThreshold, double highThreshold,
                                              int kernelSize
    )
    {
        if (!src || !mask || !dst) return;
        CV4D_TRY
            cv::textureFlattening(M(src), M(mask), M(dst), (float)lowThreshold,
                                  (float)highThreshold, kernelSize);
        CV4D_CATCH
    }
    virtual void __cdecl EdgePreservingFilter(OcvMat* src, OcvMat* dst, int flags,
                                                 double sigmaS, double sigmaR
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::edgePreservingFilter(M(src), M(dst), flags, (float)sigmaS, (float)sigmaR);
        CV4D_CATCH
    }
    virtual void __cdecl DetailEnhance(OcvMat* src, OcvMat* dst, double sigmaS, double sigmaR)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::detailEnhance(M(src), M(dst), (float)sigmaS, (float)sigmaR); CV4D_CATCH
    }
    virtual void __cdecl PencilSketch(OcvMat* src, OcvMat* dst1, OcvMat* dst2,
                                         double sigmaS, double sigmaR, double shadeFactor
    )
    {
        if (!src || !dst1 || !dst2) return;
        CV4D_TRY
            cv::pencilSketch(M(src), M(dst1), M(dst2), (float)sigmaS, (float)sigmaR, (float)shadeFactor);
        CV4D_CATCH
    }
    virtual void __cdecl Stylization(OcvMat* src, OcvMat* dst, double sigmaS, double sigmaR)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::stylization(M(src), M(dst), (float)sigmaS, (float)sigmaR); CV4D_CATCH
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvPhoto* __cdecl CreateOcvPhoto()
{
    static OcvPhoto* inst = new OcvPhoto();
    return inst;
}

// OcvPhoto 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvPhoto(OcvPhoto* p)
{
    (void)p;
}
