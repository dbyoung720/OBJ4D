//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_xobjdetect.cpp   (模块: xobjdetect WaldBoost 目标检测)
//------------------------------------------------------------------------------
//  说明: WaldBoost 级联检测器，用正样本图片 + 负样本背景图训练，
//        适合固定视角的工业/监控场景。训练较慢（分钟级），需磁盘目录。
//  典型用法:
//    det := CreateOcvWBDetector;
//    det.Train('pos/', 'neg/');
//    det.Detect(img, boxes, confidences);
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/xobjdetect.hpp>

using namespace cv4d;

class OcvWBDetector
{
public:
    cv::Ptr<cv::xobjdetect::WBDetector> impl;

    OcvWBDetector() : impl(cv::xobjdetect::WBDetector::create()) {}

    void __cdecl DestroySelf() { delete this; }

    /// posSamples: 正样本裁剪图目录；negImgs: 背景图目录
    virtual void __cdecl Train(const char* posSamples, const char* negImgs)
    {
        if (!impl || !posSamples || !negImgs) return;
        CV4D_TRY impl->train(posSamples, negImgs); CV4D_CATCH
    }

    /// 输出矩形与置信度（两个容器都会被先清空）
    virtual void __cdecl Detect(OcvMat* img, OcvRectVector* bboxes, OcvDoubleVector* confidences)
    {
        if (!impl || !img) return;
        CV4D_TRY
            std::vector<cv::Rect> r;
            std::vector<double> c;
            impl->detect(M(img), r, c);
            if (bboxes)
            {
                bboxes->v.clear();
                for (size_t i = 0; i < r.size(); ++i) bboxes->v.push_back(From(r[i]));
            }
            if (confidences)
            {
                confidences->v.clear();
                confidences->v = c;
            }
        CV4D_CATCH
    }

    /// WBDetector 只有 FileNode/FileStorage 接口，这里包装成按文件名读写
    virtual int __cdecl Load(const char* fileName)
    {
        if (!impl || !fileName) return 0;
        CV4D_TRY
            cv::FileStorage fs(fileName, cv::FileStorage::READ);
            if (!fs.isOpened()) return 0;
            impl->read(fs.root());
            return 1;
        CV4D_CATCH
        return 0;
    }

    virtual int __cdecl Save(const char* fileName)
    {
        if (!impl || !fileName) return 0;
        CV4D_TRY
            cv::FileStorage fs(fileName, cv::FileStorage::WRITE);
            if (!fs.isOpened()) return 0;
            impl->write(fs);
            return 1;
        CV4D_CATCH
        return 0;
    }
};

CV4D_API OcvWBDetector* __cdecl CreateOcvWBDetector()
{ CV4D_TRY return new OcvWBDetector(); CV4D_CATCH return nullptr; }

CV4D_API void __cdecl DestroyOcvWBDetector(OcvWBDetector* p) { if (p) p->DestroySelf(); }
