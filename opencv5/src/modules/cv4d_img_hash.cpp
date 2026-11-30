//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_img_hash.cpp   (模块: img_hash 图像哈希)
//------------------------------------------------------------------------------
//  内容: 平均值哈希 / 块均值哈希 / 颜色矩哈希 / Marr-Hildreth 哈希 /
//        感知哈希 PHash / 径向方差哈希，统一由 OcvImgHash 接口使用。
//  用法: h := CreateOcvPHash;  h.Compute(img, hash1);  d := h.Compare(hash1, hash2);
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/img_hash.hpp>

using namespace cv4d;

class OcvImgHash
{
public:
    cv::Ptr<cv::img_hash::ImgHashBase> h;

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl Compute(OcvMat* input, OcvMat* hash)
    {
        if (!input || !hash) return;
        CV4D_TRY h->compute(M(input), M(hash)); CV4D_CATCH
    }

    virtual double __cdecl Compare(OcvMat* hashOne, OcvMat* hashTwo)
    {
        if (!hashOne || !hashTwo) return 0.0;
        CV4D_TRY return h->compare(M(hashOne), M(hashTwo)); CV4D_CATCH
        return 0.0;
    }

    //--- 各算法的可选参数 -----------------------------------------------
    /// BlockMeanHash：mode = 0 (BMH_COLUMN) / 1 (BMH_ROW)
    virtual void __cdecl SetMode(int mode)
    {
        CV4D_TRY
            cv::Ptr<cv::img_hash::BlockMeanHash> p =
                h.staticCast<cv::img_hash::BlockMeanHash>();
            if (!p.empty()) p->setMode(mode);
        CV4D_CATCH
    }

    /// MarrHildrethHash：alpha 为核尺度，scale 为缩放
    virtual void __cdecl SetKernelParam(double alpha, double scale)
    {
        CV4D_TRY
            cv::Ptr<cv::img_hash::MarrHildrethHash> p =
                h.staticCast<cv::img_hash::MarrHildrethHash>();
            if (!p.empty()) p->setKernelParam((float)alpha, (float)scale);
        CV4D_CATCH
    }

    /// RadialVarianceHash：sigma 与角度线数量
    virtual void __cdecl SetSigma(double sigma)
    {
        CV4D_TRY
            cv::Ptr<cv::img_hash::RadialVarianceHash> p =
                h.staticCast<cv::img_hash::RadialVarianceHash>();
            if (!p.empty()) p->setSigma(sigma);
        CV4D_CATCH
    }

    virtual void __cdecl SetNumOfAngleLine(int n)
    {
        CV4D_TRY
            cv::Ptr<cv::img_hash::RadialVarianceHash> p =
                h.staticCast<cv::img_hash::RadialVarianceHash>();
            if (!p.empty()) p->setNumOfAngleLine(n);
        CV4D_CATCH
    }
};

#define CV4D_HASH_FACTORY(Name, Cls, Expr)                                  \
    CV4D_API OcvImgHash* __cdecl CreateOcv##Name()                          \
    {                                                                       \
        CV4D_TRY                                                            \
            OcvImgHash* o = new OcvImgHash();                               \
            o->h = Expr;                                                    \
            return o;                                                       \
        CV4D_CATCH                                                          \
        return nullptr;                                                     \
    }

CV4D_HASH_FACTORY(AverageHash,        AverageHash,        cv::img_hash::AverageHash::create())
CV4D_HASH_FACTORY(BlockMeanHash,      BlockMeanHash,      cv::img_hash::BlockMeanHash::create())
CV4D_HASH_FACTORY(ColorMomentHash,    ColorMomentHash,    cv::img_hash::ColorMomentHash::create())
CV4D_HASH_FACTORY(MarrHildrethHash,   MarrHildrethHash,   cv::img_hash::MarrHildrethHash::create())
CV4D_HASH_FACTORY(PHash,              PHash,              cv::img_hash::PHash::create())
CV4D_HASH_FACTORY(RadialVarianceHash, RadialVarianceHash, cv::img_hash::RadialVarianceHash::create())

#undef CV4D_HASH_FACTORY

CV4D_API void __cdecl DestroyOcvImgHash(OcvImgHash* p) { if (p) p->DestroySelf(); }
