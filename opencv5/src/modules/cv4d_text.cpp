//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_text.cpp   (模块: text —— 文字检测 / OCR)
//------------------------------------------------------------------------------
//  包含：
//    · OcvERFilter        Extremal Region 文字候选区检测（NM1 / NM2）
//    · OcvOCRTesseract    Tesseract OCR（需 tessdata 语言包）
//    · OcvTextDetectorCNN CNN 文本框检测（需 textbox 模型）
//    · Text_ComputeNMChannels / Text_LoadClassifierNM1
//
//  注意（SDK 环境）：
//    · ERFilter 需要 opencv_extra 的 trained_classifierNM1.xml / NM2.xml
//    · OCRTesseract 需要 tessdata/*.traineddata（tessdata_best 或 tessdata_fast）
//    · TextDetectorCNN 需要 textbox.prototxt + textbox.caffemodel
//    这些数据本 SDK 未附带；文件缺失时工厂函数返回 nil，错误信息可用
//    cv4d_GetLastError 取回。
//==============================================================================
#include "../common/ocv_common.h"

#include <opencv2/text.hpp>
#include <opencv2/text/erfilter.hpp>
#include <opencv2/text/ocr.hpp>
#include <opencv2/text/textDetector.hpp>

#include <vector>

using namespace cv4d;

namespace cv4d
{

//==============================================================================
//  ERFilter —— 只暴露矩形结果（ERStat 是带父子指针的变长树，不适合跨 DLL）
//==============================================================================
class OcvERFilter
{
public:
    OcvERFilter(const cv::Ptr<cv::text::ERFilter>& f) : p(f) {}

    void __cdecl DestroySelf() { delete this; }

    /// 运行检测，结果输出到 rects；返回区域数量
    virtual int __cdecl RunToRects(OcvMat* image, OcvRectVector* rects)
    {
        if (!image || !rects || !p) return 0;
        CV4D_TRY
            std::vector<cv::text::ERStat> regions;
            p->run(M(image), regions);
            rects->v.clear();
            rects->v.reserve(regions.size());
            for (size_t i = 0; i < regions.size(); ++i)
            {
                OcvRect r;
                r.x = regions[i].rect.x;
                r.y = regions[i].rect.y;
                r.width = regions[i].rect.width;
                r.height = regions[i].rect.height;
                rects->v.push_back(r);
            }
            return (int)regions.size();
        CV4D_CATCH
        return -1;
    }

    virtual void __cdecl SetThresholdDelta(int v) { CV4D_TRY p->setThresholdDelta(v); CV4D_CATCH }
    virtual void __cdecl SetMinArea(float v) { CV4D_TRY p->setMinArea(v); CV4D_CATCH }
    virtual void __cdecl SetMaxArea(float v) { CV4D_TRY p->setMaxArea(v); CV4D_CATCH }
    virtual void __cdecl SetMinProbability(float v) { CV4D_TRY p->setMinProbability(v); CV4D_CATCH }
    virtual void __cdecl SetMinProbabilityDiff(float v) { CV4D_TRY p->setMinProbabilityDiff(v); CV4D_CATCH }
    virtual void __cdecl SetNonMaxSuppression(int v)
    {
        CV4D_TRY p->setNonMaxSuppression(v != 0); CV4D_CATCH
    }
    virtual int __cdecl GetNumRejected()
    {
        CV4D_TRY return p->getNumRejected(); CV4D_CATCH return -1;
    }

    cv::Ptr<cv::text::ERFilter> p;
};

//==============================================================================
//  OCRTesseract
//==============================================================================
class OcvOCRTesseract
{
public:
    OcvOCRTesseract(const cv::Ptr<cv::text::OCRTesseract>& t) : p(t) {}

    void __cdecl DestroySelf() { delete this; }

    /// 整图识别，返回识别文本（Delphi 侧须立即复制）
    virtual const char* __cdecl Run(OcvMat* image, int componentLevel)
    {
        if (!image || !p) return "";
        CV4D_TRY
            std::string text;
            cv::Mat img = M(image);
            p->run(img, text, nullptr, nullptr, nullptr, componentLevel);
            return TmpStr(text);
        CV4D_CATCH
        return "";
    }

    /// 逐词识别：rects / texts / confidences 同时输出
    virtual const char* __cdecl RunEx(OcvMat* image, OcvRectVector* rects,
                                      OcvStringVector* texts, OcvFloatVector* confidences,
                                      int componentLevel)
    {
        if (!image || !p) return "";
        CV4D_TRY
            std::string text;
            std::vector<cv::Rect> rs;
            std::vector<std::string> ts;
            std::vector<float> cs;
            cv::Mat img = M(image);
            p->run(img, text, &rs, &ts, &cs, componentLevel);

            if (rects)
            {
                rects->v.clear();
                for (size_t i = 0; i < rs.size(); ++i)
                {
                    OcvRect r;
                    r.x = rs[i].x; r.y = rs[i].y;
                    r.width = rs[i].width; r.height = rs[i].height;
                    rects->v.push_back(r);
                }
            }
            if (texts)
            {
                texts->v.clear();
                texts->v.insert(texts->v.end(), ts.begin(), ts.end());
            }
            if (confidences)
            {
                confidences->v.clear();
                confidences->v.insert(confidences->v.end(), cs.begin(), cs.end());
            }
            return TmpStr(text);
        CV4D_CATCH
        return "";
    }

    virtual void __cdecl SetWhiteList(const char* chars)
    {
        if (!p) return;
        CV4D_TRY p->setWhiteList(std::string(chars ? chars : "")); CV4D_CATCH
    }

    // 注：OpenCV 5 的 OCRTesseract 已移除 setVariable，只保留 setWhiteList

    cv::Ptr<cv::text::OCRTesseract> p;
};

//==============================================================================
//  TextDetectorCNN
//==============================================================================
class OcvTextDetectorCNN
{
public:
    OcvTextDetectorCNN(const cv::Ptr<cv::text::TextDetectorCNN>& d) : p(d) {}

    void __cdecl DestroySelf() { delete this; }

    /// 返回检测到的文本框数量
    virtual int __cdecl Detect(OcvMat* image, OcvRectVector* boxes, OcvFloatVector* confidences)
    {
        if (!image || !p) return 0;
        CV4D_TRY
            std::vector<cv::Rect> bs;
            std::vector<float> cs;
            p->detect(M(image), bs, cs);
            if (boxes)
            {
                boxes->v.clear();
                for (size_t i = 0; i < bs.size(); ++i)
                {
                    OcvRect r;
                    r.x = bs[i].x; r.y = bs[i].y;
                    r.width = bs[i].width; r.height = bs[i].height;
                    boxes->v.push_back(r);
                }
            }
            if (confidences)
            {
                confidences->v.clear();
                confidences->v.insert(confidences->v.end(), cs.begin(), cs.end());
            }
            return (int)bs.size();
        CV4D_CATCH
        return -1;
    }

    cv::Ptr<cv::text::TextDetectorCNN> p;
};

} // namespace cv4d

//==============================================================================
//  工厂 / 销毁
//==============================================================================

/// classifierFile: trained_classifierNM1.xml（opencv_extra 提供）
CV4D_API OcvERFilter* __cdecl CreateOcvERFilterNM1(const char* classifierFile,
                                                   int thresholdDelta, float minArea,
                                                   float maxArea, float minProbability,
                                                   int nonMaxSuppression,
                                                   float minProbabilityDiff)
{
    if (!classifierFile) return nullptr;
    CV4D_TRY
        cv::Ptr<cv::text::ERFilter::Callback> cb =
            cv::text::loadClassifierNM1(std::string(classifierFile));
        return new OcvERFilter(cv::text::createERFilterNM1(
            cb, thresholdDelta, minArea, maxArea, minProbability,
            nonMaxSuppression != 0, minProbabilityDiff));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvERFilter* __cdecl CreateOcvERFilterNM2(const char* classifierFile,
                                                   float minProbability)
{
    if (!classifierFile) return nullptr;
    CV4D_TRY
        cv::Ptr<cv::text::ERFilter::Callback> cb =
            cv::text::loadClassifierNM2(std::string(classifierFile));
        return new OcvERFilter(cv::text::createERFilterNM2(cb, minProbability));
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvERFilter(OcvERFilter* p)
{
    if (p) p->DestroySelf();
}

/// mode: 0 = ERFILTER_NM_RGBLGrad（默认） 1 = ERFILTER_NM_IHSGrad

/// datapath: tessdata 目录；language: "eng" / "chi_sim"
/// oem: OEM_DEFAULT(3)；psm: PSM_AUTO(3) / PSM_SINGLE_BLOCK(6) …
CV4D_API OcvOCRTesseract* __cdecl CreateOcvOCRTesseract(const char* datapath,
                                                        const char* language,
                                                        const char* charWhitelist,
                                                        int oem, int psm)
{
    CV4D_TRY
        cv::Ptr<cv::text::OCRTesseract> t = cv::text::OCRTesseract::create(
            datapath, language, charWhitelist, oem, psm);
        if (t.empty()) return nullptr;
        return new OcvOCRTesseract(t);
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvOCRTesseract(OcvOCRTesseract* p)
{
    if (p) p->DestroySelf();
}

CV4D_API OcvTextDetectorCNN* __cdecl CreateOcvTextDetectorCNN(const char* modelArch,
                                                              const char* modelWeights)
{
    if (!modelArch || !modelWeights) return nullptr;
    CV4D_TRY
        cv::Ptr<cv::text::TextDetectorCNN> d = cv::text::TextDetectorCNN::create(
            std::string(modelArch), std::string(modelWeights));
        if (d.empty()) return nullptr;
        return new OcvTextDetectorCNN(d);
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvTextDetectorCNN(OcvTextDetectorCNN* p)
{
    if (p) p->DestroySelf();
}

//==============================================================================
//  OcvText : Text 模块的纯函数集合
//    Delphi 端 OcvText 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvText
{
public:
    virtual int __cdecl ComputeNMChannels(OcvMat* src, OcvMatVector* channels, int mode)
    {
        if (!src || !channels) return 0;
        CV4D_TRY
            std::vector<cv::Mat> ch;
            cv::text::computeNMChannels(M(src), ch, mode);
            channels->v.clear();
            for (size_t i = 0; i < ch.size(); ++i)
                channels->v.push_back(new OcvMat(ch[i]));
            return (int)ch.size();
        CV4D_CATCH
        return -1;
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvText* __cdecl CreateOcvText()
{
    static OcvText* inst = new OcvText();
    return inst;
}

// OcvText 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvText(OcvText* p)
{
    (void)p;
}
