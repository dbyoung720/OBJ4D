//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_face.cpp   (模块: face 人脸识别)
//------------------------------------------------------------------------------
//  内容:
//    * OcvFaceRecognizer —— cv::face::FaceRecognizer 统一接口
//        支持 LBPH / EigenFaces / FisherFaces 三种算法
//    * 工厂: CreateOcvLBPHFaceRecognizer / Eigen / Fisher
//    * OcvFaceRecognizerSF —— 深度学习人脸识别（SFace 模型，特征比对）
//
//  说明: FaceDetectorYN（人脸检测）属于 objdetect 模块，见 cv4d_objdetect.cpp。
//
//  train 的样本容器用 OcvMatVector：
//      images := CreateOcvMatVector;  images.AddPtr(...) 或用 AddMat
//      labels := CreateOcvMat(N, 1, CV_32SC1)   // 必须是整数类型
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/face.hpp>
#include <opencv2/objdetect/face.hpp>

using namespace cv4d;

namespace
{
    // OcvMatVector 里存的是 OcvMat*，OpenCV 要 vector<cv::Mat>
    void ToMatVector(OcvMatVector* src, std::vector<cv::Mat>& out)
    {
        out.clear();
        if (!src) return;
        out.reserve(src->v.size());
        for (size_t i = 0; i < src->v.size(); ++i)
            if (src->v[i]) out.push_back(M(src->v[i]));
    }
}

//------------------------------------------------------------------------------
// 人脸识别器（LBPH / Eigen / Fisher 通用）
//  槽位顺序必须与 Delphi 端 OcvFaceRecognizer 完全一致
//------------------------------------------------------------------------------
class OcvFaceRecognizer
{
public:
    OcvFaceRecognizer(const cv::Ptr<cv::face::FaceRecognizer>& r) : rec(r) {}

    void __cdecl DestroySelf() { delete this; }

    /// images: vector<Mat>（建议统一为 CV_8UC1 灰度图）；labels: N x 1 CV_32SC1
    virtual void __cdecl Train(OcvMatVector* images, OcvMat* labels)
    {
        if (!rec || !images || !labels) return;
        CV4D_TRY
            std::vector<cv::Mat> imgs;
            ToMatVector(images, imgs);
            rec->train(imgs, M(labels));
        CV4D_CATCH
    }

    /// 增量训练，只有 LBPH 支持；Eigen/Fisher 请重新 Train
    virtual void __cdecl Update(OcvMatVector* images, OcvMat* labels)
    {
        if (!rec || !images || !labels) return;
        CV4D_TRY
            std::vector<cv::Mat> imgs;
            ToMatVector(images, imgs);
            rec->update(imgs, M(labels));
        CV4D_CATCH
    }

    /// 返回 1 表示预测成功；outLabel / outConfidence 可为 nil
    virtual int __cdecl Predict(OcvMat* src, int* outLabel, double* outConfidence)
    {
        if (!rec || !src) return 0;
        CV4D_TRY
            int label = -1;
            double conf = 0.0;
            rec->predict(M(src), label, conf);
            if (outLabel)      *outLabel = label;
            if (outConfidence) *outConfidence = conf;
            return 1;
        CV4D_CATCH
        return 0;
    }

    virtual void __cdecl Write(const char* fileName)
    {
        if (!rec || !fileName) return;
        CV4D_TRY rec->write(fileName); CV4D_CATCH
    }

    virtual void __cdecl Read(const char* fileName)
    {
        if (!rec || !fileName) return;
        CV4D_TRY rec->read(fileName); CV4D_CATCH
    }

    /// 给某个 label 挂一个可读名字，例如 0 -> "张三"
    virtual void __cdecl SetLabelInfo(int label, const char* info)
    {
        if (!rec) return;
        CV4D_TRY rec->setLabelInfo(label, info ? info : ""); CV4D_CATCH
    }

    virtual const char* __cdecl GetLabelInfo(int label)
    {
        if (!rec) return "";
        CV4D_TRY return TmpStr(rec->getLabelInfo(label)); CV4D_CATCH
        return "";
    }

    /// 名字里含指定子串的所有 label，写入 outLabels
    virtual void __cdecl GetLabelsByString(const char* str, OcvIntVector* outLabels)
    {
        if (!rec || !outLabels) return;
        CV4D_TRY
            std::vector<int> v = rec->getLabelsByString(str ? str : "");
            outLabels->v = v;
        CV4D_CATCH
    }

    virtual int __cdecl IsEmpty()
    {
        if (!rec) return 1;
        CV4D_TRY return rec->empty() ? 1 : 0; CV4D_CATCH
        return 1;
    }

    virtual const char* __cdecl GetDefaultName()
    {
        if (!rec) return "";
        CV4D_TRY return TmpStr(rec->getDefaultName()); CV4D_CATCH
        return "";
    }

    cv::Ptr<cv::face::FaceRecognizer> rec;
};

CV4D_API void __cdecl DestroyOcvFaceRecognizer(OcvFaceRecognizer* p)
{
    if (p) p->DestroySelf();
}

CV4D_API OcvFaceRecognizer* __cdecl CreateOcvLBPHFaceRecognizer(
    int radius, int neighbors, int gridX, int gridY, double threshold)
{
    CV4D_TRY
        OcvFaceRecognizer* o = new OcvFaceRecognizer(
            cv::face::LBPHFaceRecognizer::create(radius, neighbors, gridX, gridY, threshold));
        return o;
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvFaceRecognizer* __cdecl CreateOcvEigenFaceRecognizer(int numComponents,
                                                                 double threshold)
{
    CV4D_TRY
        return new OcvFaceRecognizer(
            cv::face::EigenFaceRecognizer::create(numComponents, threshold));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvFaceRecognizer* __cdecl CreateOcvFisherFaceRecognizer(int numComponents,
                                                                  double threshold)
{
    CV4D_TRY
        return new OcvFaceRecognizer(
            cv::face::FisherFaceRecognizer::create(numComponents, threshold));
    CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
// SFace 深度学习人脸识别
//------------------------------------------------------------------------------
class OcvFaceRecognizerSF
{
public:
    cv::Ptr<cv::FaceRecognizerSF> sf;

    void __cdecl DestroySelf() { delete this; }

    /// srcImg 为原图，faceBox 为 (x,y,w,h) 的人脸框，输出对齐后的 112x112 人脸
    virtual void __cdecl AlignCrop(OcvMat* srcImg, OcvRect* faceBox, OcvMat* alignedImg)
    {
        if (!sf || !srcImg || !faceBox || !alignedImg) return;
        CV4D_TRY
            cv::Mat box(1, 1, CV_32SC4);
            int* pBox = box.ptr<int>(0);
            pBox[0] = faceBox->x; pBox[1] = faceBox->y;
            pBox[2] = faceBox->width; pBox[3] = faceBox->height;
            sf->alignCrop(M(srcImg), box, M(alignedImg));
        CV4D_CATCH
    }

    /// 提取特征向量（1 x 128 CV_32F）
    virtual void __cdecl Feature(OcvMat* alignedImg, OcvMat* faceFeature)
    {
        if (!sf || !alignedImg || !faceFeature) return;
        CV4D_TRY sf->feature(M(alignedImg), M(faceFeature)); CV4D_CATCH
    }

    /// disType: FR_COSINE(0) / FR_NORM_L2(1)；返回相似度
    virtual double __cdecl Match(OcvMat* feature1, OcvMat* feature2, int disType)
    {
        if (!sf || !feature1 || !feature2) return -1.0;
        CV4D_TRY return sf->match(M(feature1), M(feature2), disType); CV4D_CATCH
        return -1.0;
    }
};

CV4D_API void __cdecl DestroyOcvFaceRecognizerSF(OcvFaceRecognizerSF* p)
{
    if (p) p->DestroySelf();
}

CV4D_API OcvFaceRecognizerSF* __cdecl CreateOcvFaceRecognizerSF(const char* model,
                                                                const char* config,
                                                                int backendId, int targetId)
{
    CV4D_TRY
        OcvFaceRecognizerSF* o = new OcvFaceRecognizerSF();
        o->sf = cv::FaceRecognizerSF::create(model ? model : "", config ? config : "",
                                             backendId, targetId);
        return o;
    CV4D_CATCH
    return nullptr;
}
