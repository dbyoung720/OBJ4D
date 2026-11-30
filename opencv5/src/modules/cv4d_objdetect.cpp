//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_objdetect.cpp   (模块: objdetect 目标检测)
//  内容: 二维码/条码检测与解码、YN 人脸检测、棋盘格角点
//  说明: OpenCV 5 已移除 Haar 级联 (CascadeClassifier)，官方推荐 FaceDetectorYN。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/objdetect.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
// OcvQRCodeDetector
//------------------------------------------------------------------------------
class OcvQRCodeDetector
{
public:
    OcvQRCodeDetector() : det() {}

    /// 返回 UTF-8 字符串（内部缓冲，下次调用失效）
    virtual const char* __cdecl DetectAndDecode(OcvMat* img, OcvMat* points)
    {
        static thread_local std::string text;
        text.clear();
        if (!img) return text.c_str();
        CV4D_TRY
            if (points) text = det.detectAndDecode(M(img), M(points));
            else        text = det.detectAndDecode(M(img));
        CV4D_CATCH
        return text.c_str();
    }
    virtual bool __cdecl Detect(OcvMat* img, OcvMat* points)
    {
        if (!img || !points) return false;
        CV4D_TRY return det.detect(M(img), M(points)); CV4D_CATCH
        return false;
    }
    virtual const char* __cdecl Decode(OcvMat* img, OcvMat* points, OcvMat* straightCode)
    {
        static thread_local std::string text;
        text.clear();
        if (!img || !points) return text.c_str();
        CV4D_TRY
            text = det.decode(M(img), M(points),
                              straightCode ? M(straightCode) : cv::noArray());
        CV4D_CATCH
        return text.c_str();
    }
    virtual bool __cdecl DetectMulti(OcvMat* img, OcvMat* points)
    {
        if (!img || !points) return false;
        CV4D_TRY return det.detectMulti(M(img), M(points)); CV4D_CATCH
        return false;
    }
    virtual void __cdecl SetUseAlignmentMarkers(bool value) { det.setUseAlignmentMarkers(value); }

    cv::QRCodeDetector& Native() { return det; }
    void __cdecl DestroySelf() { delete this; }

private:
    cv::QRCodeDetector det;
};

CV4D_API OcvQRCodeDetector* __cdecl CreateOcvQRCodeDetector()
{
    CV4D_TRY return new OcvQRCodeDetector(); CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvQRCodeDetector(OcvQRCodeDetector* p)
{
    if (p) p->DestroySelf();
}

//------------------------------------------------------------------------------
// OcvFaceDetectorYN
//------------------------------------------------------------------------------
class OcvFaceDetectorYN
{
public:
    OcvFaceDetectorYN(const cv::Ptr<cv::FaceDetectorYN>& d) : det(d) {}

    virtual void __cdecl SetInputSize(int w, int h)
    {
        if (!det) return;
        CV4D_TRY det->setInputSize(cv::Size(w, h)); CV4D_CATCH
    }
    virtual void __cdecl SetScoreThreshold(float v)
    {
        if (!det) return;
        CV4D_TRY det->setScoreThreshold(v); CV4D_CATCH
    }
    virtual void __cdecl SetNMSThreshold(float v)
    {
        if (!det) return;
        CV4D_TRY det->setNMSThreshold(v); CV4D_CATCH
    }
    virtual void __cdecl SetTopK(int v)
    {
        if (!det) return;
        CV4D_TRY det->setTopK(v); CV4D_CATCH
    }
    /// faces 输出为 N x 15 的 CV_32F 矩阵（x, y, w, h, 5 个关键点, score）
    virtual int __cdecl Detect(OcvMat* image, OcvMat* faces)
    {
        if (!image || !faces || !det) return 0;
        CV4D_TRY return det->detect(M(image), M(faces)); CV4D_CATCH
        return 0;
    }

    void __cdecl DestroySelf() { delete this; }

private:
    cv::Ptr<cv::FaceDetectorYN> det;
};

CV4D_API OcvFaceDetectorYN* __cdecl CreateOcvFaceDetectorYN(const char* model, const char* config,
                                                           int inputW, int inputH,
                                                           float scoreThreshold, float nmsThreshold,
                                                           int topK)
{
    CV4D_TRY
        cv::Ptr<cv::FaceDetectorYN> d = cv::FaceDetectorYN::create(
            model ? model : "", config ? config : "", cv::Size(inputW, inputH),
            scoreThreshold, nmsThreshold, topK);
        return new OcvFaceDetectorYN(d);
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvFaceDetectorYN(OcvFaceDetectorYN* p)
{
    if (p) p->DestroySelf();
}

//------------------------------------------------------------------------------
// 棋盘格（标定用）
//------------------------------------------------------------------------------

//==============================================================================
//  OcvObjDetect : ObjDetect 模块的纯函数集合
//    Delphi 端 OcvObjDetect 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvObjDetect
{
public:
    virtual int __cdecl FindChessboardCorners(OcvMat* image, int patternW, int patternH,
                                                    OcvMat* corners, int flags
    )
    {
        if (!image || !corners) return 0;
        CV4D_TRY
            return cv::findChessboardCorners(M(image), cv::Size(patternW, patternH), M(corners), flags) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl DrawChessboardCorners(OcvMat* image, int patternW, int patternH,
                                                      OcvMat* corners, int patternWasFound
    )
    {
        if (!image || !corners) return;
        CV4D_TRY
            cv::drawChessboardCorners(M(image), cv::Size(patternW, patternH), M(corners),
                                      patternWasFound != 0);
        CV4D_CATCH
    }
    virtual int __cdecl CheckChessboard(OcvMat* image, int patternW, int patternH)
    {
        if (!image) return 0;
        CV4D_TRY return cv::checkChessboard(M(image), cv::Size(patternW, patternH)) ? 1 : 0; CV4D_CATCH
        return 0;
    }
    virtual int __cdecl Find4QuadCornerSubpix(OcvMat* image, OcvMat* corners, int regionW, int regionH)
    {
        if (!image || !corners) return 0;
        CV4D_TRY
            return cv::find4QuadCornerSubpix(M(image), M(corners), cv::Size(regionW, regionH)) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvObjDetect* __cdecl CreateOcvObjDetect()
{
    static OcvObjDetect* inst = new OcvObjDetect();
    return inst;
}

// OcvObjDetect 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvObjDetect(OcvObjDetect* p)
{
    (void)p;
}
