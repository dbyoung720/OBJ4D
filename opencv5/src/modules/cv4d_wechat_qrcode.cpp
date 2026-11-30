//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_wechat_qrcode.cpp   (模块: wechat_qrcode 微信二维码)
//------------------------------------------------------------------------------
//  说明: 相比 objdetect 里的 QRCodeDetector，WeChat 版本对模糊 / 小尺寸 /
//        倾斜的二维码识别率明显更高，但需要两个 onnx 模型文件
//        （detect.prototxt / detect.caffemodel → 现已改为 onnx）。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/wechat_qrcode.hpp>

using namespace cv4d;

class OcvWeChatQRCode
{
public:
    cv::Ptr<cv::wechat_qrcode::WeChatQRCode> qr;

    OcvWeChatQRCode(const char* detectorModel, const char* srModel)
    {
        qr = cv::makePtr<cv::wechat_qrcode::WeChatQRCode>(
                 detectorModel ? detectorModel : "",
                 srModel ? srModel : "");
    }

    void __cdecl DestroySelf() { delete this; }

    /// 检测并解码；texts 输出解码字符串，points 输出每个二维码的四个角点（Nx4 CV_32F）
    virtual int __cdecl DetectAndDecode(OcvMat* img, OcvStringVector* texts, OcvMatVector* points)
    {
        if (!img) return 0;
        CV4D_TRY
            std::vector<cv::Mat> pts;
            std::vector<std::string> r = qr->detectAndDecode(M(img), pts);
            if (texts)
            {
                texts->v.clear();
                texts->v.assign(r.begin(), r.end());
            }
            if (points)
            {
                for (size_t i = 0; i < points->v.size(); ++i) delete points->v[i];
                points->v.clear();
                for (size_t i = 0; i < pts.size(); ++i) points->v.push_back(new OcvMat(pts[i]));
            }
            return (int)r.size();
        CV4D_CATCH
        return -1;
    }

    virtual void __cdecl SetScaleFactor(double v)
    { CV4D_TRY qr->setScaleFactor((float)v); CV4D_CATCH }

    virtual double __cdecl GetScaleFactor()
    { CV4D_TRY return qr->getScaleFactor(); CV4D_CATCH return 0; }
};

CV4D_API OcvWeChatQRCode* __cdecl CreateOcvWeChatQRCode(const char* detectorModel,
                                                        const char* srModel)
{
    CV4D_TRY return new OcvWeChatQRCode(detectorModel, srModel); CV4D_CATCH return nullptr;
}

CV4D_API void __cdecl DestroyOcvWeChatQRCode(OcvWeChatQRCode* p) { if (p) p->DestroySelf(); }
