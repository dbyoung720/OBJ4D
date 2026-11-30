//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_structured_light.cpp   (模块: structured_light 结构光)
//------------------------------------------------------------------------------
//  说明: 结构光三维扫描的两半：投影图案生成 + 相机拍摄图案解码。
//          GrayCodePattern     —— 格雷码 + 全黑白图，做阴影掩码，稳定
//          SinusoidalPattern   —— 正弦相移（PSP/FTP/FAPS），精度更高
//        图案序列用 OcvMatGrid（二维表）承载：Generate 产出一行 N 张图，
//        Decode 输入同一形状（相机侧可多行 = 多视角）。
//  !! 实测提醒（OpenCV 5.10）:
//     Decode 需要**真实投影后相机采集**的图案序列。用 Generate 的输出直接回灌
//     会访问越界崩溃（已复现，arg 无关），所以本封装不保证合成数据可用；
//     实际使用请用 摄像机实拍 + 相机的 black/white 图。
//  典型用法:
//    gp := CreateOcvGrayCodePattern(1024, 768);
//    grid := CreateOcvMatGrid;
//    grid.AddRow;
//    gp.Generate(grid);            // grid 第 0 行 = 全部投影图案
//    gp.Decode(captured, disp, blackGrid, whiteGrid, 0);
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/structured_light.hpp>

using namespace cv4d;

// InputArrayOfArrays 只接受 vector<Mat>，不接受 vector<vector<Mat>>，
// 所以凡是签名是 InputArrayOfArrays 的地方都传"第一行"。
static const std::vector<cv::Mat>& FirstRow(const OcvMatGrid* g)
{
    static const std::vector<cv::Mat> empty;
    return g->g.empty() ? empty : g->g[0];
}

//------------------------------------------------------------------------------
//  GrayCodePattern
//------------------------------------------------------------------------------
class OcvGrayCodePattern
{
public:
    cv::Ptr<cv::structured_light::GrayCodePattern> impl;

    explicit OcvGrayCodePattern(const cv::Ptr<cv::structured_light::GrayCodePattern>& p) : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    /// 生成全部投影图案，写入 grid 的第 0 行（会先清空 grid）
    virtual int __cdecl Generate(OcvMatGrid* grid)
    {
        if (!impl || !grid) return 0;
        CV4D_TRY
            std::vector<cv::Mat> pats;
            bool ok = impl->generate(pats);
            grid->g.clear();
            grid->g.push_back(pats);
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    /// 解码出视差图（CV_64F）；black/white 可为 nil
    virtual int __cdecl Decode(OcvMatGrid* patternImages, OcvMat* disparityMap,
                               OcvMatGrid* blackImages, OcvMatGrid* whiteImages, int flags)
    {
        if (!impl || !patternImages || !disparityMap) return 0;
        // 合法性预检：图案数量必须等于 getNumberOfPatternImages()，且都是 8 位单通道
        if (patternImages->g.empty() || patternImages->g[0].empty()) return 0;
        const std::vector<cv::Mat>& row0 = patternImages->g[0];
        if ((int)row0.size() != (int)impl->getNumberOfPatternImages()) return 0;
        for (size_t i = 0; i < row0.size(); ++i)
            if (row0[i].empty() || row0[i].type() != CV_8UC1) return 0;
        CV4D_TRY
            bool ok = impl->decode(patternImages->g, M(disparityMap),
                                   blackImages ? cv::InputArrayOfArrays(FirstRow(blackImages))
                                               : cv::noArray(),
                                   whiteImages ? cv::InputArrayOfArrays(FirstRow(whiteImages))
                                               : cv::noArray(),
                                   flags);
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    /// 投影 1024x768 时通常是 40 张（列 10*2 + 行 10*2）
    virtual int __cdecl GetNumberOfPatternImages()
    { CV4D_TRY return impl ? (int)impl->getNumberOfPatternImages() : 0; CV4D_CATCH return 0; }

    /// 0..255，判别"亮/暗"所需的最小亮度差
    virtual void __cdecl SetWhiteThreshold(int v)
    { CV4D_TRY if (impl) impl->setWhiteThreshold((size_t)(v < 0 ? 0 : v)); CV4D_CATCH }

    /// 0..255，判别阴影掩码用的最小亮度差
    virtual void __cdecl SetBlackThreshold(int v)
    { CV4D_TRY if (impl) impl->setBlackThreshold((size_t)(v < 0 ? 0 : v)); CV4D_CATCH }

    /// 生成全黑 / 全白两张图（用于相机侧阴影掩码）
    virtual void __cdecl GetImagesForShadowMasks(OcvMat* blackImage, OcvMat* whiteImage)
    {
        if (!impl || !blackImage || !whiteImage) return;
        CV4D_TRY
            cv::Mat b, w;
            impl->getImagesForShadowMasks(b, w);
            M(blackImage) = b;
            M(whiteImage) = w;
        CV4D_CATCH
    }

    /// 相机像素 (x,y) 对应的投影仪像素
    virtual int __cdecl GetProjPixel(OcvMatGrid* patternImages, int x, int y, OcvPoint* projPix)
    {
        if (!impl || !patternImages) return 0;
        CV4D_TRY
            cv::Point p;
            bool ok = impl->getProjPixel(FirstRow(patternImages), x, y, p);
            if (projPix) *projPix = From(p);
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }
};

CV4D_API void __cdecl DestroyOcvGrayCodePattern(OcvGrayCodePattern* p) { if (p) p->DestroySelf(); }

CV4D_API OcvGrayCodePattern* __cdecl CreateOcvGrayCodePattern(int width, int height)
{
    CV4D_TRY
        return new OcvGrayCodePattern(cv::structured_light::GrayCodePattern::create(width, height));
    CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
//  SinusoidalPattern
//------------------------------------------------------------------------------
class OcvSinusoidalPattern
{
public:
    cv::Ptr<cv::structured_light::SinusoidalPattern> impl;

    explicit OcvSinusoidalPattern(const cv::Ptr<cv::structured_light::SinusoidalPattern>& p) : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    virtual int __cdecl Generate(OcvMatGrid* grid)
    {
        if (!impl || !grid) return 0;
        CV4D_TRY
            std::vector<cv::Mat> pats;
            bool ok = impl->generate(pats);
            grid->g.clear();
            grid->g.push_back(pats);
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    virtual int __cdecl Decode(OcvMatGrid* patternImages, OcvMat* disparityMap,
                               OcvMatGrid* blackImages, OcvMatGrid* whiteImages, int flags)
    {
        if (!impl || !patternImages || !disparityMap) return 0;
        // 合法性预检：至少一行、且都是 8 位单通道
        if (patternImages->g.empty() || patternImages->g[0].empty()) return 0;
        const std::vector<cv::Mat>& row0 = patternImages->g[0];
        for (size_t i = 0; i < row0.size(); ++i)
            if (row0[i].empty() || row0[i].type() != CV_8UC1) return 0;
        CV4D_TRY
            bool ok = impl->decode(patternImages->g, M(disparityMap),
                                   blackImages ? cv::InputArrayOfArrays(FirstRow(blackImages))
                                               : cv::noArray(),
                                   whiteImages ? cv::InputArrayOfArrays(FirstRow(whiteImages))
                                               : cv::noArray(),
                                   flags);
            return ok ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    /// 由多张相移图案算包裹相位（CV_32F）
    virtual void __cdecl ComputePhaseMap(OcvMatGrid* patternImages, OcvMat* wrappedPhaseMap,
                                         OcvMat* shadowMask, OcvMat* fundamental)
    {
        if (!impl || !patternImages || !wrappedPhaseMap) return;
        CV4D_TRY
            impl->computePhaseMap(FirstRow(patternImages), M(wrappedPhaseMap),
                                  shadowMask ? cv::_OutputArray(M(shadowMask)) : cv::noArray(),
                                  fundamental ? cv::_InputArray(M(fundamental)) : cv::noArray());
        CV4D_CATCH
    }

    /// 解包裹相位（camW/camH 为相机分辨率）
    virtual void __cdecl UnwrapPhaseMap(OcvMat* wrappedPhaseMap, OcvMat* unwrappedPhaseMap,
                                        int camW, int camH, OcvMat* shadowMask)
    {
        if (!impl || !wrappedPhaseMap || !unwrappedPhaseMap) return;
        CV4D_TRY
            impl->unwrapPhaseMap(M(wrappedPhaseMap), M(unwrappedPhaseMap),
                                 cv::Size(camW, camH),
                                 shadowMask ? cv::_InputArray(M(shadowMask)) : cv::noArray());
        CV4D_CATCH
    }

    /// 投影仪与相机解包裹相位图之间的对应点
    virtual void __cdecl FindProCamMatches(OcvMat* projUnwrappedPhaseMap,
                                           OcvMat* camUnwrappedPhaseMap,
                                           OcvMatGrid* matches)
    {
        if (!impl || !projUnwrappedPhaseMap || !camUnwrappedPhaseMap || !matches) return;
        CV4D_TRY
            std::vector<cv::Mat> m;
            impl->findProCamMatches(M(projUnwrappedPhaseMap), M(camUnwrappedPhaseMap), m);
            matches->g.clear();
            matches->g.push_back(m);
        CV4D_CATCH
    }

    virtual void __cdecl ComputeDataModulationTerm(OcvMatGrid* patternImages,
                                                   OcvMat* dataModulationTerm,
                                                   OcvMat* shadowMask)
    {
        if (!impl || !patternImages || !dataModulationTerm) return;
        CV4D_TRY
            impl->computeDataModulationTerm(FirstRow(patternImages), M(dataModulationTerm),
                                            shadowMask ? cv::_InputArray(M(shadowMask))
                                                       : cv::noArray());
        CV4D_CATCH
    }
};

CV4D_API void __cdecl DestroyOcvSinusoidalPattern(OcvSinusoidalPattern* p) { if (p) p->DestroySelf(); }

/// methodId: 0=FTP  1=PSP  2=FAPS（默认 PSP）
CV4D_API OcvSinusoidalPattern* __cdecl CreateOcvSinusoidalPattern(
    int width, int height, int nbrOfPeriods, float shiftValue, int methodId, bool horizontal)
{
    CV4D_TRY
        cv::Ptr<cv::structured_light::SinusoidalPattern::Params> pr =
            cv::makePtr<cv::structured_light::SinusoidalPattern::Params>();
        pr->width = width;
        pr->height = height;
        pr->nbrOfPeriods = nbrOfPeriods;
        pr->shiftValue = shiftValue;
        pr->methodId = methodId;
        pr->horizontal = horizontal;
        pr->setMarkers = false;
        return new OcvSinusoidalPattern(cv::structured_light::SinusoidalPattern::create(pr));
    CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
//  图案容器
//------------------------------------------------------------------------------
CV4D_API OcvMatGrid* __cdecl CreateOcvMatGrid()
{ CV4D_TRY return new OcvMatGrid(); CV4D_CATCH return nullptr; }

CV4D_API void __cdecl DestroyOcvMatGrid(OcvMatGrid* p) { if (p) p->DestroySelf(); }
