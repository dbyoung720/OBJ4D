//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_reg.cpp   (模块: reg 图像配准 / 直接法对齐)
//------------------------------------------------------------------------------
//  说明: 本模块用直接法（像素灰度）求解两幅图之间的参数变换。
//        两条主线:
//          Map     —— 坐标变换本身（Shift / Affine / Projec）
//          Mapper  —— 求解算法（GradShift/GradEuclid/GradSimilar/
//                     GradAffine/GradProj，以及多分辨率的 Pyramid 包装）
//  !! 实测注意事项（本 SDK 构建，务必遵守）:
//     1. 输入必须是 CV_32F 单通道；直接喂 CV_8U 会得到完全错误的结果
//        （单步估计恒接近 0）。调用前先 img.ConvertTo(f32, CV_32F, 1, 0)。
//     2. MapperGrad* 的 calculate() 只做 **一次** Gauss-Newton 迭代。实测把上
//        一次结果当 init 再调用几乎不改善（模块内部并不继续迭代），
//        位移 <= 3px 时单步误差约 0.2~0.3px；更大位移需要外部多尺度策略。
//     3. MapperPyramid 在本构建下不稳定：CV_32F 输入会直接崩溃，
//        CV_8U 输入虽不崩但数值不对。建议不要使用，改用 (2) 的循环方式。
//  典型用法:
//    img1.ConvertTo(a, CV_32F, 1, 0);
//    img2.ConvertTo(b, CV_32F, 1, 0);
//    m := CreateOcvRegMapperShift;
//    r := CreateOcvRegMapShift;
//    m.Calculate(a, b, nil, r);          // 一步
//    m.Calculate(a, b, r, r);            // 再走一步（可重复 N 次）
//    r.Warp(a, warped);
//==============================================================================
#include "../common/ocv_common.h"
// reg 模块没有 umbrella 头，需要逐个包含
#include <opencv2/reg/mapshift.hpp>
#include <opencv2/reg/mapaffine.hpp>
#include <opencv2/reg/mapprojec.hpp>
#include <opencv2/reg/mapper.hpp>
#include <opencv2/reg/mappergradshift.hpp>
#include <opencv2/reg/mappergradeuclid.hpp>
#include <opencv2/reg/mappergradsimilar.hpp>
#include <opencv2/reg/mappergradaffine.hpp>
#include <opencv2/reg/mappergradproj.hpp>
#include <opencv2/reg/mapperpyramid.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
//  Map：任意变换（内部按 0/1/2 区分 Shift / Affine / Projec）
//------------------------------------------------------------------------------
class OcvRegMap
{
public:
    cv::Ptr<cv::reg::Map> impl;

    OcvRegMap() {}
    explicit OcvRegMap(const cv::Ptr<cv::reg::Map>& m) : impl(m) {}

    void __cdecl DestroySelf() { delete this; }

    // ---- Map 基础 ----
    virtual void __cdecl Warp(OcvMat* img1, OcvMat* img2)
    {
        if (!impl || !img1 || !img2) return;
        CV4D_TRY impl->warp(M(img1), M(img2)); CV4D_CATCH
    }

    virtual void __cdecl InverseWarp(OcvMat* img1, OcvMat* img2)
    {
        if (!impl || !img1 || !img2) return;
        CV4D_TRY impl->inverseWarp(M(img1), M(img2)); CV4D_CATCH
    }

    /// 把逆变换写入 dst（dst 必须已经由某个工厂创建，实现按 dst 的类型决定：
    /// 若 dst 为空指针则自动创建同类型）
    virtual void __cdecl InverseMapTo(OcvRegMap* dst)
    {
        if (!impl || !dst) return;
        CV4D_TRY dst->impl = impl->inverseMap(); CV4D_CATCH
    }

    /// 复合：先当前变换，再 other
    virtual void __cdecl Compose(OcvRegMap* other)
    {
        if (!impl || !other || other->impl.empty()) return;
        CV4D_TRY impl->compose(other->impl); CV4D_CATCH
    }

    virtual void __cdecl Scale(double factor)
    { CV4D_TRY if (impl) impl->scale(factor); CV4D_CATCH }

    /// 0=Shift  1=Affine  2=Projec  -1=未知
    virtual int __cdecl GetMapType()
    {
        if (impl.empty()) return -1;
        CV4D_TRY
            if (!impl.dynamicCast<cv::reg::MapShift>().empty())  return 0;
            if (!impl.dynamicCast<cv::reg::MapAffine>().empty()) return 1;
            if (!impl.dynamicCast<cv::reg::MapProjec>().empty()) return 2;
        CV4D_CATCH
        return -1;
    }

    // ---- MapShift ----
    /// 2x1 CV_64F 平移向量
    virtual void __cdecl GetShift(OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY
            cv::Ptr<cv::reg::MapShift> s = impl.dynamicCast<cv::reg::MapShift>();
            if (s.empty()) return;
            cv::Mat m; s->getShift(m); dst->Native() = m;
        CV4D_CATCH
    }

    // ---- MapAffine ----
    /// 2x3 CV_64F 仿射矩阵 [linTr | shift]
    virtual void __cdecl GetAffine(OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY
            cv::Ptr<cv::reg::MapAffine> a = impl.dynamicCast<cv::reg::MapAffine>();
            if (a.empty()) return;
            cv::Mat lin, sh, out(2, 3, CV_64F);
            a->getLinTr(lin);
            a->getShift(sh);
            lin.copyTo(out.colRange(0, 2));
            sh.copyTo(out.colRange(2, 3));
            dst->Native() = out;
        CV4D_CATCH
    }

    /// 注意：MapAffine 只提供 getLinTr/getShift 没有 setter，
    /// 所以这里用新矩阵重建一个 MapAffine 替换内部的 impl。
    virtual void __cdecl SetAffine(OcvMat* aff)
    {
        if (!aff || M(aff).rows != 2 || M(aff).cols != 3) return;
        CV4D_TRY
            if (impl.dynamicCast<cv::reg::MapAffine>().empty()) return;
            cv::Mat m = M(aff);
            impl = cv::makePtr<cv::reg::MapAffine>(m.colRange(0, 2), m.colRange(2, 3));
        CV4D_CATCH
    }

    /// 2x2 线性部分
    virtual void __cdecl GetLinTr(OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY
            cv::Ptr<cv::reg::MapAffine> a = impl.dynamicCast<cv::reg::MapAffine>();
            if (a.empty()) return;
            cv::Mat m; a->getLinTr(m); dst->Native() = m;
        CV4D_CATCH
    }

    /// 3x3 CV_64F 投影矩阵
    virtual void __cdecl GetProjTr(OcvMat* dst)
    {
        if (!dst) return;
        CV4D_TRY
            cv::Ptr<cv::reg::MapProjec> p = impl.dynamicCast<cv::reg::MapProjec>();
            if (p.empty()) return;
            cv::Mat m; p->getProjTr(m); dst->Native() = m;
        CV4D_CATCH
    }

    /// 同 SetAffine：MapProjec 没有 setProjTr，用构造重建
    virtual void __cdecl SetProjTr(OcvMat* prj)
    {
        if (!prj || M(prj).rows != 3 || M(prj).cols != 3) return;
        CV4D_TRY
            if (impl.dynamicCast<cv::reg::MapProjec>().empty()) return;
            impl = cv::makePtr<cv::reg::MapProjec>(M(prj));
        CV4D_CATCH
    }

    /// 把投影矩阵归一化（最后一项化为 1）
    virtual void __cdecl Normalize()
    {
        CV4D_TRY
            cv::Ptr<cv::reg::MapProjec> p = impl.dynamicCast<cv::reg::MapProjec>();
            if (!p.empty()) p->normalize();
        CV4D_CATCH
    }
};

CV4D_API void __cdecl DestroyOcvRegMap(OcvRegMap* p) { if (p) p->DestroySelf(); }

/// 空平移变换（单位）
CV4D_API OcvRegMap* __cdecl CreateOcvRegMapShift()
{ CV4D_TRY return new OcvRegMap(cv::makePtr<cv::reg::MapShift>()); CV4D_CATCH return nullptr; }

/// 2x1 CV_64F 平移量
CV4D_API OcvRegMap* __cdecl CreateOcvRegMapShiftFrom(OcvMat* shift)
{
    if (!shift) return nullptr;
    CV4D_TRY return new OcvRegMap(cv::makePtr<cv::reg::MapShift>(M(shift))); CV4D_CATCH
    return nullptr;
}

/// 单位仿射
CV4D_API OcvRegMap* __cdecl CreateOcvRegMapAffine()
{ CV4D_TRY return new OcvRegMap(cv::makePtr<cv::reg::MapAffine>()); CV4D_CATCH return nullptr; }

/// linTr: 2x2 CV_64F 线性部分；shift: 2x1 CV_64F 平移
CV4D_API OcvRegMap* __cdecl CreateOcvRegMapAffineFrom(OcvMat* linTr, OcvMat* shift)
{
    if (!linTr || !shift) return nullptr;
    CV4D_TRY
        return new OcvRegMap(cv::makePtr<cv::reg::MapAffine>(M(linTr), M(shift)));
    CV4D_CATCH
    return nullptr;
}

/// 单位投影变换
CV4D_API OcvRegMap* __cdecl CreateOcvRegMapProjec()
{ CV4D_TRY return new OcvRegMap(cv::makePtr<cv::reg::MapProjec>()); CV4D_CATCH return nullptr; }

/// projTr: 3x3 CV_64F 投影矩阵
CV4D_API OcvRegMap* __cdecl CreateOcvRegMapProjecFrom(OcvMat* projTr)
{
    if (!projTr) return nullptr;
    CV4D_TRY return new OcvRegMap(cv::makePtr<cv::reg::MapProjec>(M(projTr))); CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
//  Mapper：求解器
//------------------------------------------------------------------------------
class OcvRegMapper
{
public:
    cv::Ptr<cv::reg::Mapper> impl;

    OcvRegMapper() {}
    explicit OcvRegMapper(const cv::Ptr<cv::reg::Mapper>& m) : impl(m) {}

    void __cdecl DestroySelf() { delete this; }

    /// 求解 img1 -> img2 的变换；init 可为 nil；结果写入 result（不能为 nil）
    virtual void __cdecl Calculate(OcvMat* img1, OcvMat* img2,
                                   OcvRegMap* init, OcvRegMap* result)
    {
        if (!impl || !img1 || !img2 || !result) return;
        CV4D_TRY
            cv::Ptr<cv::reg::Map> ini = (init && !init->impl.empty())
                                        ? init->impl : cv::Ptr<cv::reg::Map>();
            result->impl = impl->calculate(M(img1), M(img2), ini);
        CV4D_CATCH
    }

    /// 该 Mapper 对应的单位变换
    virtual void __cdecl GetMap(OcvRegMap* dst)
    {
        if (!impl || !dst) return;
        CV4D_TRY dst->impl = impl->getMap(); CV4D_CATCH
    }
};

CV4D_API void __cdecl DestroyOcvRegMapper(OcvRegMapper* p) { if (p) p->DestroySelf(); }

CV4D_API OcvRegMapper* __cdecl CreateOcvRegMapperShift()
{ CV4D_TRY return new OcvRegMapper(cv::makePtr<cv::reg::MapperGradShift>()); CV4D_CATCH return nullptr; }

CV4D_API OcvRegMapper* __cdecl CreateOcvRegMapperEuclid()
{ CV4D_TRY return new OcvRegMapper(cv::makePtr<cv::reg::MapperGradEuclid>()); CV4D_CATCH return nullptr; }

CV4D_API OcvRegMapper* __cdecl CreateOcvRegMapperSimilar()
{ CV4D_TRY return new OcvRegMapper(cv::makePtr<cv::reg::MapperGradSimilar>()); CV4D_CATCH return nullptr; }

CV4D_API OcvRegMapper* __cdecl CreateOcvRegMapperAffine()
{ CV4D_TRY return new OcvRegMapper(cv::makePtr<cv::reg::MapperGradAffine>()); CV4D_CATCH return nullptr; }

CV4D_API OcvRegMapper* __cdecl CreateOcvRegMapperProj()
{ CV4D_TRY return new OcvRegMapper(cv::makePtr<cv::reg::MapperGradProj>()); CV4D_CATCH return nullptr; }

/// 多分辨率（高斯金字塔）包装，内部反复调用 base 对应的 Mapper
CV4D_API OcvRegMapper* __cdecl CreateOcvRegMapperPyramid(OcvRegMapper* base)
{
    if (!base || base->impl.empty()) return nullptr;
    CV4D_TRY return new OcvRegMapper(cv::makePtr<cv::reg::MapperPyramid>(base->impl)); CV4D_CATCH
    return nullptr;
}
