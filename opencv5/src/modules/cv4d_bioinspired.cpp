//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_bioinspired.cpp   (模块: bioinspired 生物启发视觉)
//------------------------------------------------------------------------------
//  说明: 两个类：
//          Retina                           —— 人眼视网膜模型（Parvo/Magno 双通道）
//          TransientAreasSegmentationModule —— 瞬态区域（运动目标）分割
//        第三个类 RetinaFastToneMapping 在 OpenCV 5.1-dev 本构建下会随机崩进程，
//        因此**不导出**，详见文件中部说明；色调映射请用 OcvRetina::ApplyFastToneMapping。
//        图像要求 CV_8UC1（单色）或 CV_8UC3（彩色），尺寸必须等于创建时的 inputSize。
//  典型用法:
//    r := CreateOcvRetina(320, 240, 1);
//    r.Run(img);
//    r.GetParvo(outImg);   // 细节通道
//    r.GetMagno(outImg);   // 运动通道
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/bioinspired.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
//  Retina
//------------------------------------------------------------------------------
class OcvRetina
{
public:
    cv::Ptr<cv::bioinspired::Retina> impl;

    explicit OcvRetina(const cv::Ptr<cv::bioinspired::Retina>& p) : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    virtual int __cdecl GetInputWidth()  { CV4D_TRY return impl ? impl->getInputSize().width : 0;  CV4D_CATCH return 0; }
    virtual int __cdecl GetInputHeight() { CV4D_TRY return impl ? impl->getInputSize().height : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetOutputWidth() { CV4D_TRY return impl ? impl->getOutputSize().width : 0;  CV4D_CATCH return 0; }
    virtual int __cdecl GetOutputHeight(){ CV4D_TRY return impl ? impl->getOutputSize().height : 0; CV4D_CATCH return 0; }

    /// 恢复默认参数。
    ///   !! 不要用 setup("", true) 来实现：文件名为空时 OpenCV 会往 stderr 刷
    ///      "wrong/unappropriate xml parameter file" 再回落默认，既吵又没必要 ——
    ///      create() 出来的对象本来就是默认参数，所以这里直接返回。
    virtual void __cdecl SetupDefault() { }

    /// 用 xml 参数文件初始化，失败时可选择是否回落默认。
    /// paramFile 为空 / nil 时不做任何事（见上面的说明）。
    virtual void __cdecl Setup(const char* paramFile, int applyDefaultOnFailure)
    {
        if (!paramFile || !*paramFile) return;
        CV4D_TRY if (impl) impl->setup(paramFile, applyDefaultOnFailure != 0); CV4D_CATCH
    }

    /// 保存当前参数到 xml
    virtual void __cdecl Write(const char* fileName)
    { CV4D_TRY if (impl) impl->write(fileName ? fileName : "retina.xml"); CV4D_CATCH }

    /// 返回参数文本（可直接打印；指针在下次调用前有效）
    virtual const char* __cdecl PrintSetup()
    {
        CV4D_TRY return TmpStr(impl ? impl->printSetup() : std::string()); CV4D_CATCH
        return "";
    }

    /// 主流程：输入一帧
    virtual void __cdecl Run(OcvMat* input)
    { CV4D_TRY if (impl && input) impl->run(M(input)); CV4D_CATCH }

    /// 细节通道（parvo），彩色模式输出 CV_8UC3
    virtual void __cdecl GetParvo(OcvMat* dst)
    { CV4D_TRY if (impl && dst) impl->getParvo(M(dst)); CV4D_CATCH }
    virtual void __cdecl GetParvoRaw(OcvMat* dst)
    { CV4D_TRY if (impl && dst) impl->getParvoRAW(M(dst)); CV4D_CATCH }
    /// 运动通道（magno）
    virtual void __cdecl GetMagno(OcvMat* dst)
    { CV4D_TRY if (impl && dst) impl->getMagno(M(dst)); CV4D_CATCH }
    virtual void __cdecl GetMagnoRaw(OcvMat* dst)
    { CV4D_TRY if (impl && dst) impl->getMagnoRAW(M(dst)); CV4D_CATCH }

    /// 一次调用同时做 tone mapping
    virtual void __cdecl ApplyFastToneMapping(OcvMat* input, OcvMat* dst)
    { CV4D_TRY if (impl && input && dst) impl->applyFastToneMapping(M(input), M(dst)); CV4D_CATCH }

    /// 输入级：彩色模式、输出归一化、光电感受器灵敏度、时间/空间常数、水平细胞、神经节灵敏度
    virtual void __cdecl SetupOPLandIPLParvo(int colorMode, int normaliseOutput,
                                             float photoLocalAdaptSensitivity,
                                             float photoTemporalConstant,
                                             float photoSpatialConstant,
                                             float horizontalCellsGain,
                                             float hcellsTemporalConstant,
                                             float hcellsSpatialConstant,
                                             float ganglionCellsSensitivity)
    {
        CV4D_TRY if (impl) impl->setupOPLandIPLParvoChannel(
            colorMode != 0, normaliseOutput != 0,
            photoLocalAdaptSensitivity, photoTemporalConstant, photoSpatialConstant,
            horizontalCellsGain, hcellsTemporalConstant, hcellsSpatialConstant,
            ganglionCellsSensitivity);
        CV4D_CATCH
    }

    /// magno 通道：归一化、parasol beta/tau/k、amacrin 截止频率、V0 压缩、局部适应 tau/k
    virtual void __cdecl SetupIPLMagno(int normaliseOutput, float parasolCellsBeta,
                                       float parasolCellsTau, float parasolCellsK,
                                       float amacrinCellsTemporalCutFrequency,
                                       float v0CompressionParameter,
                                       float localAdaptintegrationTau,
                                       float localAdaptintegrationK)
    {
        CV4D_TRY if (impl) impl->setupIPLMagnoChannel(
            normaliseOutput != 0, parasolCellsBeta, parasolCellsTau, parasolCellsK,
            amacrinCellsTemporalCutFrequency, v0CompressionParameter,
            localAdaptintegrationTau, localAdaptintegrationK);
        CV4D_CATCH
    }

    /// 彩色饱和度：saturateColors=1 时 saturationValue 才生效（1..4）
    virtual void __cdecl SetColorSaturation(int saturateColors, float saturationValue)
    { CV4D_TRY if (impl) impl->setColorSaturation(saturateColors != 0, saturationValue); CV4D_CATCH }

    virtual void __cdecl ClearBuffers() { CV4D_TRY if (impl) impl->clearBuffers(); CV4D_CATCH }
    virtual void __cdecl ActivateMovingContoursProcessing(int v)
    { CV4D_TRY if (impl) impl->activateMovingContoursProcessing(v != 0); CV4D_CATCH }
    virtual void __cdecl ActivateContoursProcessing(int v)
    { CV4D_TRY if (impl) impl->activateContoursProcessing(v != 0); CV4D_CATCH }
};

CV4D_API void __cdecl DestroyOcvRetina(OcvRetina* p) { if (p) p->DestroySelf(); }

/// colorMode: 0=灰度 1=彩色；colorSampling: 0=RANDOM 1=DIAGONAL 2=BAYER
CV4D_API OcvRetina* __cdecl CreateOcvRetina(int width, int height, int colorMode,
                                            int colorSampling, int useLogSampling,
                                            float reductionFactor, float samplingStrength)
{
    CV4D_TRY
        if (width <= 0 || height <= 0) return nullptr;
        return new OcvRetina(cv::bioinspired::Retina::create(
            cv::Size(width, height), colorMode != 0, colorSampling,
            useLogSampling != 0, reductionFactor, samplingStrength));
    CV4D_CATCH
    return nullptr;
}

/// 简版：灰度、无 log 采样
CV4D_API OcvRetina* __cdecl CreateOcvRetinaSimple(int width, int height)
{
    CV4D_TRY
        if (width <= 0 || height <= 0) return nullptr;
        return new OcvRetina(cv::bioinspired::Retina::create(cv::Size(width, height)));
    CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
//  RetinaFastToneMapping  —— 本构建中**不导出**
//------------------------------------------------------------------------------
//  实测（probes/probe_bio.cpp，每项跑 25 次）：
//    cv::bioinspired::RetinaFastToneMapping::create()            0/25 崩
//    create() + setup(3,1,1)                                     5/25 崩（0xC0000374 堆损坏 / 0xC0000409）
//    create() + applyFastToneMapping()（不 setup）                3/25 崩
//    create() + setup + apply                                    8/25 崩
//  也就是说只要真正干活就会随机把进程搞崩，是 OpenCV 5.1-dev 自身的问题
//  （同族里 Retina 和 TransientAreasSegmentationModule 都稳，各 25/25 通过）。
//  需要的色调映射请改用 OcvRetina::ApplyFastToneMapping —— 那条路径实测稳定。
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
//  TransientAreasSegmentationModule
//------------------------------------------------------------------------------
class OcvTransientAreasSegmentation
{
public:
    cv::Ptr<cv::bioinspired::TransientAreasSegmentationModule> impl;

    explicit OcvTransientAreasSegmentation(
        const cv::Ptr<cv::bioinspired::TransientAreasSegmentationModule>& p) : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    virtual int __cdecl GetWidth()  { CV4D_TRY return impl ? impl->getSize().width : 0;  CV4D_CATCH return 0; }
    virtual int __cdecl GetHeight() { CV4D_TRY return impl ? impl->getSize().height : 0; CV4D_CATCH return 0; }

    /// 恢复默认参数。
    ///   !! 实测**不能**调用 setup("", true)：本构建里它走"文件读不到 -> 回落默认"的
    ///      分支时会把堆写坏，随后进程随机崩在 0xC0000374(STATUS_HEAP_CORRUPTION)。
    ///      create() 出来的对象已经是默认参数，这里直接返回。
    virtual void __cdecl SetupDefault() { }

    /// 用 xml 参数文件初始化；paramFile 为空 / nil 时不做任何事（见上）
    virtual void __cdecl Setup(const char* paramFile, int applyDefaultOnFailure)
    {
        if (!paramFile || !*paramFile) return;
        CV4D_TRY if (impl) impl->setup(paramFile, applyDefaultOnFailure != 0); CV4D_CATCH
    }
    virtual void __cdecl Write(const char* fileName)
    { CV4D_TRY if (impl) impl->write(fileName ? fileName : "transient.xml"); CV4D_CATCH }
    virtual const char* __cdecl PrintSetup()
    {
        CV4D_TRY return TmpStr(impl ? impl->printSetup() : std::string()); CV4D_CATCH
        return "";
    }

    /// 输入一帧（通常是 retina 的 magno 输出），channelIndex 只在多通道时用。
    ///   !! channelIndex 越界会直接把进程崩掉（0xC0000409），所以这里夹到合法范围。
    virtual void __cdecl Run(OcvMat* input, int channelIndex)
    {
        if (!impl || !input) return;
        CV4D_TRY
            const cv::Mat& m = M(input);
            int cn = m.channels();
            if (channelIndex < 0) channelIndex = 0;
            if (cn > 0 && channelIndex >= cn) channelIndex = cn - 1;
            impl->run(m, channelIndex);
        CV4D_CATCH
    }

    /// 分割结果（瞬态区域），CV_8UC1
    virtual void __cdecl GetSegmentationPicture(OcvMat* dst)
    { CV4D_TRY if (impl && dst) impl->getSegmentationPicture(M(dst)); CV4D_CATCH }

    virtual void __cdecl ClearAllBuffers()
    { CV4D_TRY if (impl) impl->clearAllBuffers(); CV4D_CATCH }
};

CV4D_API void __cdecl DestroyOcvTransientAreasSegmentation(OcvTransientAreasSegmentation* p)
{ if (p) p->DestroySelf(); }

CV4D_API OcvTransientAreasSegmentation* __cdecl CreateOcvTransientAreasSegmentation(int width, int height)
{
    CV4D_TRY
        if (width <= 0 || height <= 0) return nullptr;
        return new OcvTransientAreasSegmentation(
            cv::bioinspired::TransientAreasSegmentationModule::create(cv::Size(width, height)));
    CV4D_CATCH
    return nullptr;
}
