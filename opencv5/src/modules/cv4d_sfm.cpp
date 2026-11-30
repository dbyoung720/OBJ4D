//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_sfm.cpp   (模块: sfm 运动恢复结构)
//------------------------------------------------------------------------------
//  说明: Structure from Motion 的基础构件 + 一条端到端流水线。
//        基础构件（本质矩阵/基础矩阵/投影矩阵/三角化）全部是无状态函数；
//        Reconstruct 走 libmv（本 SDK 已带 Ceres），由多帧 2D 轨迹恢复位姿与三维点。
//
//  数据约定（很重要，全模块统一）:
//    2D 点：每帧一个 Mat，尺寸 2xN，类型 CV_64F（不是 Nx2！）
//    3D 点：3xN CV_64F
//    K：3x3 CV_64F；R：3x3；t：3x1
//  Reconstruct 只做纯几何求解，对离群点非常敏感，先用 RANSAC 清理轨迹。
//
//  !! 所有输入矩阵必须**填满**再传进来 !!
//     CreateOcvMat 和 cv::Mat 一样不清零，矩阵里是上一手残留的随机值。
//     K 少写一个非对角元素、t 只写 (0,0) 剩两个元素没写，都会让
//     KRtFromProjection 吐出 tz=1e248 之类的天文数字、三角化误差变 INF。
//     在 Delphi 侧养成习惯：CreateOcvMat 之后先 SetTo(0,0,0,0,nil)，
//     或者直接用 m.CreateZeros / m.CreateEye。
//     实测（probes/probe_sfm4.cpp，300 次迭代）：补齐初始化后 sfm 这一组
//     函数 100% 稳定；早先"sfm 非确定性"的判断是测试代码漏初始化造成的误判。
//==============================================================================
#include "../common/ocv_common.h"
// reconstruct 在头文件里被 CERES_FOUND 包着；本 SDK 的 sfm 已经带 Ceres
// （opencv_sfm5.dll 里能找到 ?reconstruct@sfm@cv@@ 符号），所以这里直接打开。
#define CERES_FOUND 1
#include <opencv2/sfm.hpp>
#include <opencv2/sfm/robust.hpp>

using namespace cv4d;

//==============================================================================
//  OcvSfm : 纯函数集合
//    Delphi 端 OcvSfm 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvSfm
{
public:
    void __cdecl DestroySelf() { delete this; }

    // ---------------- 投影矩阵 <-> K,R,t ----------------
    virtual void __cdecl ProjectionFromKRt(OcvMat* K, OcvMat* R, OcvMat* t, OcvMat* P)
    { CV4D_TRY if (P) cv::sfm::projectionFromKRt(M(K), M(R), M(t), M(P)); CV4D_CATCH }

    virtual void __cdecl KRtFromProjection(OcvMat* P, OcvMat* K, OcvMat* R, OcvMat* t)
    { CV4D_TRY cv::sfm::KRtFromProjection(M(P), M(K), M(R), M(t)); CV4D_CATCH }

    // ---------------- 本质矩阵 / 基础矩阵 ----------------
    virtual void __cdecl EssentialFromFundamental(OcvMat* F, OcvMat* K1, OcvMat* K2, OcvMat* E)
    { CV4D_TRY cv::sfm::essentialFromFundamental(M(F), M(K1), M(K2), M(E)); CV4D_CATCH }

    virtual void __cdecl FundamentalFromEssential(OcvMat* E, OcvMat* K1, OcvMat* K2, OcvMat* F)
    { CV4D_TRY cv::sfm::fundamentalFromEssential(M(E), M(K1), M(K2), M(F)); CV4D_CATCH }

    virtual void __cdecl EssentialFromRt(OcvMat* R1, OcvMat* t1, OcvMat* R2, OcvMat* t2, OcvMat* E)
    { CV4D_TRY cv::sfm::essentialFromRt(M(R1), M(t1), M(R2), M(t2), M(E)); CV4D_CATCH }

    virtual void __cdecl FundamentalFromProjections(OcvMat* P1, OcvMat* P2, OcvMat* F)
    { CV4D_TRY cv::sfm::fundamentalFromProjections(M(P1), M(P2), M(F)); CV4D_CATCH }

    /// 由 F 反推两个投影矩阵（相差一个 4 参数族，取标准解）
    virtual void __cdecl ProjectionsFromFundamental(OcvMat* F, OcvMat* P1, OcvMat* P2)
    { CV4D_TRY cv::sfm::projectionsFromFundamental(M(F), M(P1), M(P2)); CV4D_CATCH }

    /// 归一化 F（F33 = 1）
    virtual void __cdecl NormalizeFundamental(OcvMat* F, OcvMat* Fn)
    { CV4D_TRY cv::sfm::normalizeFundamental(M(F), M(Fn)); CV4D_CATCH }

    /// 八点法解 F；x1/x2 必须是 2xN CV_64F
    virtual void __cdecl NormalizedEightPointSolver(OcvMat* x1, OcvMat* x2, OcvMat* F)
    { CV4D_TRY cv::sfm::normalizedEightPointSolver(M(x1), M(x2), M(F)); CV4D_CATCH }

    /// RANSAC 七点法；返回最优误差，inliers 输出 1xN CV_32S
    virtual double __cdecl FundamentalFromCorrespondences7PointRobust(
        OcvMat* x1, OcvMat* x2, double maxError, OcvMat* F, OcvMat* inliers,
        double outliersProbability)
    {
        if (!x1 || !x2 || !F) return -1;
        CV4D_TRY
            cv::Mat inl;
            double e = cv::sfm::fundamentalFromCorrespondences7PointRobust(
                M(x1), M(x2), maxError, M(F), inl, outliersProbability);
            if (inliers) M(inliers) = inl;
            return e;
        CV4D_CATCH
        return -1;
    }

    /// RANSAC 八点法
    virtual double __cdecl FundamentalFromCorrespondences8PointRobust(
        OcvMat* x1, OcvMat* x2, double maxError, OcvMat* F, OcvMat* inliers,
        double outliersProbability)
    {
        if (!x1 || !x2 || !F) return -1;
        CV4D_TRY
            cv::Mat inl;
            double e = cv::sfm::fundamentalFromCorrespondences8PointRobust(
                M(x1), M(x2), maxError, M(F), inl, outliersProbability);
            if (inliers) M(inliers) = inl;
            return e;
        CV4D_CATCH
        return -1;
    }

    // ---------------- 运动恢复 ----------------
    /// 由本质矩阵分解出 4 组 (R,t) 候选（每组都是一个 Mat）
    virtual void __cdecl MotionFromEssential(OcvMat* E, OcvMatVector* Rs, OcvMatVector* ts)
    {
        if (!E) return;
        CV4D_TRY
            std::vector<cv::Mat> rv, tv;
            cv::sfm::motionFromEssential(M(E), rv, tv);
            FillVec(Rs, rv);
            FillVec(ts, tv);
        CV4D_CATCH
    }

    /// 用一对点从 4 组候选里挑出唯一解（返回候选下标）
    virtual int __cdecl MotionFromEssentialChooseSolution(OcvMatVector* Rs, OcvMatVector* ts,
                                                          OcvMat* K1, OcvMat* x1,
                                                          OcvMat* K2, OcvMat* x2)
    {
        if (!Rs || !ts || !K1 || !K2 || !x1 || !x2) return -1;
        CV4D_TRY
            std::vector<cv::Mat> rv, tv;
            for (size_t i = 0; i < Rs->v.size(); ++i) rv.push_back(Rs->v[i]->Native());
            for (size_t i = 0; i < ts->v.size(); ++i) tv.push_back(ts->v[i]->Native());
            return cv::sfm::motionFromEssentialChooseSolution(rv, tv, M(K1), M(x1), M(K2), M(x2));
        CV4D_CATCH
        return -1;
    }

    /// 两个相机位姿之间的相对运动
    virtual void __cdecl RelativeCameraMotion(OcvMat* R1, OcvMat* t1, OcvMat* R2, OcvMat* t2,
                                              OcvMat* R, OcvMat* t)
    { CV4D_TRY cv::sfm::relativeCameraMotion(M(R1), M(t1), M(R2), M(t2), M(R), M(t)); CV4D_CATCH }

    // ---------------- 三角化 / 深度 ----------------
    /// points2d: 每帧一个 2xN CV_64F；projections: 每帧一个 3x4 CV_64F；points3d 输出 3xN
    virtual void __cdecl TriangulatePoints(OcvMatVector* points2d, OcvMatVector* projections,
                                           OcvMat* points3d)
    {
        if (!points2d || !projections || !points3d) return;
        CV4D_TRY
            std::vector<cv::Mat> p2, pr;
            for (size_t i = 0; i < points2d->v.size(); ++i) p2.push_back(points2d->v[i]->Native());
            for (size_t i = 0; i < projections->v.size(); ++i) pr.push_back(projections->v[i]->Native());
            cv::sfm::triangulatePoints(p2, pr, M(points3d));
        CV4D_CATCH
    }

    /// 单个点在相机 (R,t) 下的深度 = (R*X)(2) + t(2)
    ///   R 必须 3x3、t 必须 3x1；X 为 3x1（欧氏）或 4x1（齐次）
    ///   !! cv::sfm::depth 不是"矩阵批量算深度"，一次只算一个点，返回 double
    virtual double __cdecl Depth(OcvMat* R, OcvMat* t, OcvMat* X)
    {
        if (!R || !t || !X) return 0.0;
        CV4D_TRY return cv::sfm::depth(M(R), M(t), M(X)); CV4D_CATCH
        return 0.0;
    }

    // ---------------- 坐标变换 ----------------
    /// 2xN -> 3xN（补 1）
    virtual void __cdecl EuclideanToHomogeneous(OcvMat* x, OcvMat* X)
    { CV4D_TRY cv::sfm::euclideanToHomogeneous(M(x), M(X)); CV4D_CATCH }

    /// 3xN -> 2xN（除以最后一行）
    virtual void __cdecl HomogeneousToEuclidean(OcvMat* X, OcvMat* x)
    { CV4D_TRY cv::sfm::homogeneousToEuclidean(M(X), M(x)); CV4D_CATCH }

    /// 用 4x4 变换矩阵批量变换点（2xN 或 3xN）
    virtual void __cdecl ApplyTransformationToPoints(OcvMat* points, OcvMat* T, OcvMat* transformed)
    { CV4D_TRY cv::sfm::applyTransformationToPoints(M(points), M(T), M(transformed)); CV4D_CATCH }

    /// 正交相机情形下由两组 2D 点估计朝向：x2 = projection * (s*R*x1 + t)
    virtual void __cdecl ComputeOrientation(OcvMatVector* x1, OcvMatVector* x2,
                                            OcvMat* R, OcvMat* t, double s)
    {
        if (!x1 || !x2 || !R || !t) return;
        CV4D_TRY
            std::vector<cv::Mat> a, b;
            for (size_t i = 0; i < x1->v.size(); ++i) a.push_back(x1->v[i]->Native());
            for (size_t i = 0; i < x2->v.size(); ++i) b.push_back(x2->v[i]->Native());
            cv::sfm::computeOrientation(a, b, M(R), M(t), s);
        CV4D_CATCH
    }

    // ---------------- 归一化 / 预处理 ----------------
    virtual void __cdecl NormalizePoints(OcvMat* x, OcvMat* xNorm, OcvMat* T)
    { CV4D_TRY cv::sfm::normalizePoints(M(x), M(xNorm), M(T)); CV4D_CATCH }

    virtual void __cdecl NormalizeIsotropicPoints(OcvMat* x, OcvMat* xNorm, OcvMat* T)
    { CV4D_TRY cv::sfm::normalizeIsotropicPoints(M(x), M(xNorm), M(T)); CV4D_CATCH }

    virtual void __cdecl PreconditionerFromPoints(OcvMat* points, OcvMat* T)
    { CV4D_TRY cv::sfm::preconditionerFromPoints(M(points), M(T)); CV4D_CATCH }

    virtual void __cdecl IsotropicPreconditionerFromPoints(OcvMat* points, OcvMat* T)
    { CV4D_TRY cv::sfm::isotropicPreconditionerFromPoints(M(points), M(T)); CV4D_CATCH }

    /// 按行求均值与方差；mean 3x1，variance 3x1
    virtual void __cdecl MeanAndVarianceAlongRows(OcvMat* A, OcvMat* mean, OcvMat* variance)
    { CV4D_TRY cv::sfm::meanAndVarianceAlongRows(M(A), M(mean), M(variance)); CV4D_CATCH }

    // ---------------- 端到端重建（libmv / Ceres）----------------
    /// points2d: 每帧一个 2xN CV_64F；K 为初值（会原地被细化）；
    /// Rs/Ts 输出每帧位姿（容器会先清空），points3d 输出 3xN
    virtual int __cdecl Reconstruct(OcvMatVector* points2d, OcvMatVector* Rs, OcvMatVector* Ts,
                                    OcvMat* K, OcvMat* points3d, int isProjective)
    {
        if (!points2d || !Rs || !Ts || !K || !points3d) return 0;
        CV4D_TRY
            std::vector<cv::Mat> p2, rv, tv;
            for (size_t i = 0; i < points2d->v.size(); ++i) p2.push_back(points2d->v[i]->Native());
            cv::sfm::reconstruct(p2, rv, tv, M(K), M(points3d), isProjective != 0);
            FillVec(Rs, rv);
            FillVec(Ts, tv);
            return (int)rv.size();
        CV4D_CATCH
        return 0;
    }

private:
    static void FillVec(OcvMatVector* dst, const std::vector<cv::Mat>& src)
    {
        if (!dst) return;
        for (size_t i = 0; i < dst->v.size(); ++i) delete dst->v[i];
        dst->v.clear();
        for (size_t i = 0; i < src.size(); ++i) dst->v.push_back(new OcvMat(src[i]));
    }
};

CV4D_API OcvSfm* __cdecl CreateOcvSfm()
{ CV4D_TRY return new OcvSfm(); CV4D_CATCH return nullptr; }
CV4D_API void __cdecl DestroyOcvSfm(OcvSfm* p) { if (p) p->DestroySelf(); }
