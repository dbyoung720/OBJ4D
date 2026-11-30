//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_xphoto.cpp   (模块: xphoto 扩展照片处理)
//------------------------------------------------------------------------------
//  内容: 油画效果、Bm3d 去噪、白平衡（Simple / GrayWorld / LearningBased）、
//        通道增益校正。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/xphoto.hpp>
#include <opencv2/core/ocl.hpp>

using namespace cv4d;

//--- 自由函数 -----------------------------------------------------------
/// code: CV_8UC1 / CV_8UC3

/// 简化版油画（自动按通道数选择 code）

/// 按各通道增益调整白平衡

//--- 白平衡 -------------------------------------------------------------
class OcvWhiteBalancer
{
public:
    cv::Ptr<cv::xphoto::WhiteBalancer> wb;

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl BalanceWhite(OcvMat* src, OcvMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY wb->balanceWhite(M(src), M(dst)); CV4D_CATCH
    }

    //--- SimpleWB 参数 ----------------------------------------------------
    virtual double __cdecl GetInputMin()
    { CV4D_TRY return wb.staticCast<cv::xphoto::SimpleWB>()->getInputMin(); CV4D_CATCH return 0; }
    virtual void __cdecl SetInputMin(double v)
    { CV4D_TRY wb.staticCast<cv::xphoto::SimpleWB>()->setInputMin((float)v); CV4D_CATCH }

    virtual double __cdecl GetInputMax()
    { CV4D_TRY return wb.staticCast<cv::xphoto::SimpleWB>()->getInputMax(); CV4D_CATCH return 0; }
    virtual void __cdecl SetInputMax(double v)
    { CV4D_TRY wb.staticCast<cv::xphoto::SimpleWB>()->setInputMax((float)v); CV4D_CATCH }

    virtual double __cdecl GetOutputMin()
    { CV4D_TRY return wb.staticCast<cv::xphoto::SimpleWB>()->getOutputMin(); CV4D_CATCH return 0; }
    virtual void __cdecl SetOutputMin(double v)
    { CV4D_TRY wb.staticCast<cv::xphoto::SimpleWB>()->setOutputMin((float)v); CV4D_CATCH }

    virtual double __cdecl GetOutputMax()
    { CV4D_TRY return wb.staticCast<cv::xphoto::SimpleWB>()->getOutputMax(); CV4D_CATCH return 0; }
    virtual void __cdecl SetOutputMax(double v)
    { CV4D_TRY wb.staticCast<cv::xphoto::SimpleWB>()->setOutputMax((float)v); CV4D_CATCH }

    virtual double __cdecl GetP()
    { CV4D_TRY return wb.staticCast<cv::xphoto::SimpleWB>()->getP(); CV4D_CATCH return 0; }
    virtual void __cdecl SetP(double v)
    { CV4D_TRY wb.staticCast<cv::xphoto::SimpleWB>()->setP((float)v); CV4D_CATCH }

    virtual double __cdecl GetSaturationThreshold()
    { CV4D_TRY return wb.staticCast<cv::xphoto::GrayworldWB>()->getSaturationThreshold(); CV4D_CATCH return 0; }
    virtual void __cdecl SetSaturationThreshold(double v)
    { CV4D_TRY wb.staticCast<cv::xphoto::GrayworldWB>()->setSaturationThreshold((float)v); CV4D_CATCH }

    //--- LearningBasedWB 参数 ---------------------------------------------
    virtual int  __cdecl GetRangeMaxVal()
    { CV4D_TRY return wb.staticCast<cv::xphoto::LearningBasedWB>()->getRangeMaxVal(); CV4D_CATCH return 0; }
    virtual void __cdecl SetRangeMaxVal(int v)
    { CV4D_TRY wb.staticCast<cv::xphoto::LearningBasedWB>()->setRangeMaxVal(v); CV4D_CATCH }

    virtual int  __cdecl GetHistBinNum()
    { CV4D_TRY return wb.staticCast<cv::xphoto::LearningBasedWB>()->getHistBinNum(); CV4D_CATCH return 0; }
    virtual void __cdecl SetHistBinNum(int v)
    { CV4D_TRY wb.staticCast<cv::xphoto::LearningBasedWB>()->setHistBinNum(v); CV4D_CATCH }

    virtual void __cdecl ExtractSimpleFeatures(OcvMat* src, OcvMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY
            wb.staticCast<cv::xphoto::LearningBasedWB>()->extractSimpleFeatures(M(src), M(dst));
        CV4D_CATCH
    }
};

#define CV4D_WB_FACTORY(Name, Expr)                                         \
    CV4D_API OcvWhiteBalancer* __cdecl CreateOcv##Name()                    \
    {                                                                       \
        CV4D_TRY                                                            \
            OcvWhiteBalancer* o = new OcvWhiteBalancer();                   \
            o->wb = Expr;                                                   \
            return o;                                                       \
        CV4D_CATCH                                                          \
        return nullptr;                                                     \
    }

CV4D_WB_FACTORY(SimpleWB,        cv::xphoto::createSimpleWB())
CV4D_WB_FACTORY(GrayworldWB,     cv::xphoto::createGrayworldWB())
CV4D_WB_FACTORY(LearningBasedWB, cv::xphoto::createLearningBasedWB(std::string()))

#undef CV4D_WB_FACTORY

CV4D_API void __cdecl DestroyOcvWhiteBalancer(OcvWhiteBalancer* p) { if (p) p->DestroySelf(); }

//==============================================================================
//  OcvXPhoto : Xphoto 模块的纯函数集合
//    Delphi 端 OcvXPhoto 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvXPhoto
{
public:
    virtual void __cdecl OilPainting(OcvMat* src, OcvMat* dst, int size,
                                         int dynRatio, int code
    )
    {
        if (!src || !dst) return;
        CV4D_TRY cv::xphoto::oilPainting(M(src), M(dst), size, dynRatio, code); CV4D_CATCH
    }
    virtual void __cdecl OilPainting2(OcvMat* src, OcvMat* dst, int size, int dynRatio)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::xphoto::oilPainting(M(src), M(dst), size, dynRatio); CV4D_CATCH
    }
    virtual void __cdecl ApplyChannelGains(OcvMat* src, OcvMat* dst,
                                               double bGain, double gGain, double rGain
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::xphoto::applyChannelGains(M(src), M(dst), (float)bGain, (float)gGain, (float)rGain);
        CV4D_CATCH
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvXPhoto* __cdecl CreateOcvXPhoto()
{
    static OcvXPhoto* inst = new OcvXPhoto();
    return inst;
}

// OcvXPhoto 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvXPhoto(OcvXPhoto* p)
{
    (void)p;
}
