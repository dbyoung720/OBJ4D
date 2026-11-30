//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_freetype.cpp   (模块: freetype 字体渲染)
//------------------------------------------------------------------------------
//  说明: 用于在图像上绘制 UTF-8 文本（支持中文）。
//        Delphi 侧字符串请先用 cv4d_UTF8() 转成 PAnsiChar（UTF-8 编码）。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/freetype.hpp>

using namespace cv4d;

class OcvFreeType2
{
public:
    cv::Ptr<cv::freetype::FreeType2> ft2;

    OcvFreeType2() { ft2 = cv::freetype::createFreeType2(); }

    void __cdecl DestroySelf() { delete this; }

    /// idx: 字体索引（ttc 文件用，普通 ttf 传 0）
    virtual void __cdecl LoadFontData(const char* fontFileName, int idx)
    { CV4D_TRY if (fontFileName) ft2->loadFontData(fontFileName, idx); CV4D_CATCH }

    /// 从内存加载字体
    virtual void __cdecl LoadFontDataFromMemory(const unsigned char* buf, int size, int idx)
    { CV4D_TRY if (buf && size > 0) ft2->loadFontData((char*)buf, (size_t)size, idx); CV4D_CATCH }

    virtual void __cdecl SetSplitNumber(int num)
    { CV4D_TRY ft2->setSplitNumber(num); CV4D_CATCH }

    /// thickness < 0 表示填充
    virtual void __cdecl PutText(OcvMat* img, const char* text, int orgX, int orgY,
                                 int fontHeight, OcvScalar color, int thickness,
                                 int lineType, int bottomLeftOrigin)
    {
        if (!img || !text) return;
        CV4D_TRY
            ft2->putText(M(img), text, cv::Point(orgX, orgY), fontHeight, To(color),
                         thickness, lineType, bottomLeftOrigin != 0);
        CV4D_CATCH
    }

    /// 返回文本外框尺寸，baseLine 输出基线偏移
    virtual void __cdecl GetTextSize(const char* text, int fontHeight, int thickness,
                                     OcvSize* outSize, int* baseLine)
    {
        if (!text) return;
        CV4D_TRY
            int bl = 0;
            cv::Size s = ft2->getTextSize(text, fontHeight, thickness, &bl);
            if (outSize) { outSize->width = s.width; outSize->height = s.height; }
            if (baseLine) *baseLine = bl;
        CV4D_CATCH
    }
};

CV4D_API OcvFreeType2* __cdecl CreateOcvFreeType2()
{
    CV4D_TRY return new OcvFreeType2(); CV4D_CATCH return nullptr;
}

CV4D_API void __cdecl DestroyOcvFreeType2(OcvFreeType2* p) { if (p) p->DestroySelf(); }
