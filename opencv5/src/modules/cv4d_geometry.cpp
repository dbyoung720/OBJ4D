//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_geometry.cpp   (模块: geometry 计算几何 / 3D 点云分割)
//------------------------------------------------------------------------------
//  说明: OpenCV 5 把原来的 calib3d + 部分 ptcloud 拆成了 geometry 模块。
//        2D 部分（contourArea / minAreaRect / moments ...）已在 imgproc 里封装，
//        这里只补 OpenCV 5 新增的 3D 点云部分：
//          SACSegmentation —— RANSAC 拟合平面 / 球（自定义模型约束不支持回调）
//          RegionGrowing3D —— 按法向夹角做区域生长分割
//          采样与法向估计   —— voxelGrid / farthestPoint / randomSampling / normalEstimate
//  点云格式: Nx3 CV_32F（或 3xN）
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/geometry.hpp>
#include <opencv2/flann.hpp>
#include <algorithm>

using namespace cv4d;

//------------------------------------------------------------------------------
//  SACSegmentation：RANSAC 拟合平面/球
//------------------------------------------------------------------------------
class OcvSacSegmentation
{
public:
    cv::Ptr<cv::SACSegmentation> impl;

    explicit OcvSacSegmentation(const cv::Ptr<cv::SACSegmentation>& p) : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    /// input_pts: Nx3 CV_32F；labels: Nx1 CV_32S；models: 每行一个模型的系数（CV_64F）
    /// 返回最终得到的模型个数
    virtual int __cdecl Segment(OcvMat* inputPts, OcvMat* labels, OcvMat* models)
    {
        if (!impl || !inputPts || !labels || !models) return 0;
        CV4D_TRY
            cv::Mat lb, md;
            int n = impl->segment(M(inputPts), lb, md);
            M(labels) = lb;
            M(models) = md;
            return n;
        CV4D_CATCH
        return 0;
    }

    /// 0=PLANE（系数 a,b,c,d） 1=SPHERE（系数 cx,cy,cz,r）
    virtual void __cdecl SetSacModelType(int v) { CV4D_TRY if (impl) impl->setSacModelType((cv::SacModelType)v); CV4D_CATCH }
    virtual int  __cdecl GetSacModelType() { CV4D_TRY return impl ? (int)impl->getSacModelType() : 0; CV4D_CATCH return 0; }

    /// 目前只有 0=RANSAC
    virtual void __cdecl SetSacMethodType(int v) { CV4D_TRY if (impl) impl->setSacMethodType((cv::SacMethod)v); CV4D_CATCH }
    virtual int  __cdecl GetSacMethodType() { CV4D_TRY return impl ? (int)impl->getSacMethodType() : 0; CV4D_CATCH return 0; }

    /// 内点判定阈值（点到模型的距离）
    virtual void   __cdecl SetDistanceThreshold(double v) { CV4D_TRY if (impl) impl->setDistanceThreshold(v); CV4D_CATCH }
    virtual double __cdecl GetDistanceThreshold() { CV4D_TRY return impl ? impl->getDistanceThreshold() : 0.0; CV4D_CATCH return 0.0; }

    /// 只对带半径的模型（球）有效
    virtual void __cdecl SetRadiusLimits(double rmin, double rmax)
    { CV4D_TRY if (impl) impl->setRadiusLimits(rmin, rmax); CV4D_CATCH }
    virtual void __cdecl GetRadiusLimits(double* rmin, double* rmax)
    {
        double a = 0, b = 0;
        CV4D_TRY if (impl) impl->getRadiusLimits(a, b); CV4D_CATCH
        if (rmin) *rmin = a;
        if (rmax) *rmax = b;
    }

    virtual void __cdecl SetMaxIterations(int v) { CV4D_TRY if (impl) impl->setMaxIterations(v); CV4D_CATCH }
    virtual int  __cdecl GetMaxIterations() { CV4D_TRY return impl ? impl->getMaxIterations() : 0; CV4D_CATCH return 0; }

    virtual void   __cdecl SetConfidence(double v) { CV4D_TRY if (impl) impl->setConfidence(v); CV4D_CATCH }
    virtual double __cdecl GetConfidence() { CV4D_TRY return impl ? impl->getConfidence() : 0.0; CV4D_CATCH return 0.0; }

    /// 期望找到的模型个数（0 = 尽量多）
    virtual void __cdecl SetNumberOfModelsExpected(int v)
    { CV4D_TRY if (impl) impl->setNumberOfModelsExpected(v); CV4D_CATCH }
    virtual int __cdecl GetNumberOfModelsExpected()
    { CV4D_TRY return impl ? impl->getNumberOfModelsExpected() : 0; CV4D_CATCH return 0; }

    virtual void __cdecl SetParallel(int v) { CV4D_TRY if (impl) impl->setParallel(v != 0); CV4D_CATCH }
    virtual int  __cdecl GetParallel() { CV4D_TRY return (impl && impl->isParallel()) ? 1 : 0; CV4D_CATCH return 0; }

    /// 随机数种子状态，用于复现同一次分割结果
    virtual void   __cdecl SetRandomGeneratorState(double v)
    { CV4D_TRY if (impl) impl->setRandomGeneratorState((uint64)v); CV4D_CATCH }
    virtual double __cdecl GetRandomGeneratorState()
    { CV4D_TRY return impl ? (double)impl->getRandomGeneratorState() : 0.0; CV4D_CATCH return 0.0; }
};

CV4D_API void __cdecl DestroyOcvSacSegmentation(OcvSacSegmentation* p) { if (p) p->DestroySelf(); }

/// modelType: 0=PLANE 1=SPHERE；method: 0=RANSAC
CV4D_API OcvSacSegmentation* __cdecl CreateOcvSacSegmentation(int modelType, int method,
                                                              double threshold, int maxIterations)
{
    CV4D_TRY
        return new OcvSacSegmentation(cv::SACSegmentation::create(
            (cv::SacModelType)modelType, (cv::SacMethod)method, threshold, maxIterations));
    CV4D_CATCH
    return nullptr;
}

//------------------------------------------------------------------------------
//  RegionGrowing3D：按法向夹角做区域生长
//------------------------------------------------------------------------------
class OcvRegionGrowing3D
{
public:
    cv::Ptr<cv::RegionGrowing3D> impl;

    explicit OcvRegionGrowing3D(const cv::Ptr<cv::RegionGrowing3D>& p) : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    /// input_pts: Nx3 CV_32F；normals: Nx3 CV_32F；nnIdx 可传 nil（内部用 kd-tree 找近邻）
    /// regions 输出每个区域的点索引列表（每个元素是一个 1xM CV_32S），labels 为 Nx1 CV_32S
    ///
    /// !! segment 的 nn_idx 参数类型是 InputArrayOfArrays，内部走 getMatVector()，
    ///    要求"每点一个 Mat"（size() == 点数）。直接丢一个 NxK 的 Mat 进去会被当成
    ///    1 个元素，断言 pts_size == nn_idx.size() 立刻失败，甚至把进程搞崩。
    ///    所以这里统一在内部拼成 vector<vector<int>>（每点一行近邻索引）：
    ///      nnIdx = nil        -> flann kd-tree 现场算 K 近邻
    ///      nnIdx = NxK CV_32S -> 逐行拆开（负数表示该行提前结束）
    virtual int __cdecl Segment(OcvMatVector* regions, OcvMat* labels,
                                OcvMat* inputPts, OcvMat* normals, OcvMat* nnIdx)
    {
        if (!impl || !inputPts || !normals || !labels) return 0;
        CV4D_TRY
            // !! regions 这个输出参数在 OpenCV 内部是
            //      *(std::vector<std::vector<int>>*)regions_idx_.getObj()
            //    也就是说必须传 std::vector<std::vector<int>>，传 vector<Mat>
            //    会被强行 reinterpret_cast，直接把堆写坏（实测崩在 opencv_core5）。
            std::vector<std::vector<int> > regs;
            cv::Mat lb;

            // ---- 先把近邻索引整理成 NxK 的 CV_32S ----
            cv::Mat knn;
            if (nnIdx && !M(nnIdx).empty())
            {
                knn = M(nnIdx);
                if (knn.type() != CV_32S) knn.convertTo(knn, CV_32S);
            }
            else
            {
                // 点云整理成 "行是点、列是坐标"
                cv::Mat data = M(inputPts);
                if (data.rows <= 3 && data.cols > 3) cv::transpose(data, data);
                if (data.type() != CV_32F) data.convertTo(data, CV_32F);

                // getMaxNumberOfNeighbors() 的默认值是 INT_MAX（"不限"），
                // 不能直接拿去建 kd-tree，这里夹到 [2, 点数]，默认取 10。
                int k = impl->getMaxNumberOfNeighbors();
                const int nPts = data.rows;
                if (k < 2 || k > nPts) k = 10;
                if (k > nPts) k = nPts;

                cv::flann::Index index(data, cv::flann::KDTreeIndexParams(4));
                cv::Mat dists(nPts, k, CV_32F);
                knn.create(nPts, k, CV_32S);
                index.knnSearch(data, knn, dists, k, cv::flann::SearchParams(32));
            }

            // ---- NxK Mat -> vector<vector<int>>（每点一个元素）----
            std::vector<std::vector<int> > nnv(static_cast<size_t>(knn.rows));
            for (int i = 0; i < knn.rows; ++i)
            {
                const int* row = knn.ptr<int>(i);
                nnv[i].reserve(static_cast<size_t>(knn.cols));
                for (int j = 0; j < knn.cols; ++j)
                {
                    if (row[j] < 0) break;          // 负数表示本行结束
                    nnv[i].push_back(row[j]);
                }
            }

            int n = impl->segment(regs, lb, M(inputPts), M(normals), nnv);
            M(labels) = lb;
            if (regions)
            {
                for (size_t i = 0; i < regions->v.size(); ++i) delete regions->v[i];
                regions->v.clear();
                for (size_t i = 0; i < regs.size(); ++i)
                {
                    // 每个区域转成 1xM CV_32S 的点索引
                    cv::Mat m(1, (int)regs[i].size(), CV_32S,
                              regs[i].empty() ? nullptr : (void*)regs[i].data());
                    cv::Mat cp;
                    if (regs[i].empty()) cp = cv::Mat(1, 0, CV_32S);
                    else                 m.copyTo(cp);
                    regions->v.push_back(new OcvMat(cp));
                }
            }
            return n;
        CV4D_CATCH
        return 0;
    }

    virtual void __cdecl SetMinSize(int v) { CV4D_TRY if (impl) impl->setMinSize(v); CV4D_CATCH }
    virtual int  __cdecl GetMinSize() { CV4D_TRY return impl ? impl->getMinSize() : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetMaxSize(int v) { CV4D_TRY if (impl) impl->setMaxSize(v); CV4D_CATCH }
    virtual int  __cdecl GetMaxSize() { CV4D_TRY return impl ? impl->getMaxSize() : 0; CV4D_CATCH return 0; }

    /// 1 = 平滑模式（比较当前点与邻居法向），0 = 比较种子点与当前点法向
    virtual void __cdecl SetSmoothModeFlag(int v) { CV4D_TRY if (impl) impl->setSmoothModeFlag(v != 0); CV4D_CATCH }
    virtual int  __cdecl GetSmoothModeFlag() { CV4D_TRY return (impl && impl->getSmoothModeFlag()) ? 1 : 0; CV4D_CATCH return 0; }

    /// 法向夹角阈值，弧度；默认 30 度
    virtual void   __cdecl SetSmoothnessThreshold(double v) { CV4D_TRY if (impl) impl->setSmoothnessThreshold(v); CV4D_CATCH }
    virtual double __cdecl GetSmoothnessThreshold() { CV4D_TRY return impl ? impl->getSmoothnessThreshold() : 0.0; CV4D_CATCH return 0.0; }

    /// 曲率阈值，默认 0.05；未设置曲率时该项不生效
    virtual void   __cdecl SetCurvatureThreshold(double v) { CV4D_TRY if (impl) impl->setCurvatureThreshold(v); CV4D_CATCH }
    virtual double __cdecl GetCurvatureThreshold() { CV4D_TRY return impl ? impl->getCurvatureThreshold() : 0.0; CV4D_CATCH return 0.0; }

    virtual void __cdecl SetMaxNumberOfNeighbors(int v)
    { CV4D_TRY if (impl) impl->setMaxNumberOfNeighbors(v); CV4D_CATCH }
    virtual int __cdecl GetMaxNumberOfNeighbors()
    { CV4D_TRY return impl ? impl->getMaxNumberOfNeighbors() : 0; CV4D_CATCH return 0; }

    virtual void __cdecl SetNumberOfRegions(int v) { CV4D_TRY if (impl) impl->setNumberOfRegions(v); CV4D_CATCH }
    virtual int  __cdecl GetNumberOfRegions() { CV4D_TRY return impl ? impl->getNumberOfRegions() : 0; CV4D_CATCH return 0; }

    virtual void __cdecl SetNeedSort(int v) { CV4D_TRY if (impl) impl->setNeedSort(v != 0); CV4D_CATCH }
    virtual int  __cdecl GetNeedSort() { CV4D_TRY return (impl && impl->getNeedSort()) ? 1 : 0; CV4D_CATCH return 0; }

    /// 种子点索引，1xN 或 Nx1 CV_32S；传 nil 则用默认策略
    virtual void __cdecl SetSeeds(OcvMat* v)
    { CV4D_TRY if (impl) { if (v) impl->setSeeds(M(v)); else impl->setSeeds(cv::noArray()); } CV4D_CATCH }
    virtual void __cdecl GetSeeds(OcvMat* dst) { CV4D_TRY if (impl && dst) impl->getSeeds(M(dst)); CV4D_CATCH }

    /// 每点曲率，Nx1 CV_32F；不设则传 nil
    virtual void __cdecl SetCurvatures(OcvMat* v)
    { CV4D_TRY if (impl) { if (v) impl->setCurvatures(M(v)); else impl->setCurvatures(cv::noArray()); } CV4D_CATCH }
    virtual void __cdecl GetCurvatures(OcvMat* dst) { CV4D_TRY if (impl && dst) impl->getCurvatures(M(dst)); CV4D_CATCH }
};

CV4D_API void __cdecl DestroyOcvRegionGrowing3D(OcvRegionGrowing3D* p) { if (p) p->DestroySelf(); }

CV4D_API OcvRegionGrowing3D* __cdecl CreateOcvRegionGrowing3D()
{
    CV4D_TRY return new OcvRegionGrowing3D(cv::RegionGrowing3D::create()); CV4D_CATCH
    return nullptr;
}

//==============================================================================
//  OcvGeometry : 点云采样 / 法向估计（无状态纯函数集合）
//    Delphi 端 OcvGeometry 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvGeometry
{
public:
    void __cdecl DestroySelf() { delete this; }

    /// 体素栅格降采样；flags 输出 1xN CV_8S（1 = 该点被选为体素代表），返回选中点数（= 体素数）
    virtual int __cdecl VoxelGridSampling(OcvMat* flags, OcvMat* inputPts,
                                          float length, float width, float height)
    {
        if (!flags || !inputPts) return 0;
        CV4D_TRY
            cv::Mat f;
            int n = cv::voxelGridSampling(f, M(inputPts), length, width, height);
            M(flags) = f;
            return n;
        CV4D_CATCH
        return 0;
    }

    /// 最远点采样；flags 输出 1xN CV_8S（1 = 选中），返回选中点数；sampleSize 必须 < 点数
    virtual int __cdecl FarthestPointSampling(OcvMat* flags, OcvMat* inputPts,
                                              int sampleSize, float distLowerLimit)
    {
        if (!flags || !inputPts) return 0;
        CV4D_TRY
            cv::Mat f;
            int n = cv::farthestPointSampling(f, M(inputPts), sampleSize, distLowerLimit, nullptr);
            M(flags) = f;
            return n;
        CV4D_CATCH
        return 0;
    }

    /// 按比例的最远点采样，scale ∈ (0,1)
    virtual int __cdecl FarthestPointSamplingScale(OcvMat* flags, OcvMat* inputPts,
                                                   float scale, float distLowerLimit)
    {
        if (!flags || !inputPts) return 0;
        CV4D_TRY
            cv::Mat f;
            int n = cv::farthestPointSampling(f, M(inputPts), scale, distLowerLimit, nullptr);
            M(flags) = f;
            return n;
        CV4D_CATCH
        return 0;
    }

    /// 随机采样出固定点数，结果放在 sampled（Kx3 CV_32F）；sampleSize 必须 < 点数
    virtual void __cdecl RandomSampling(OcvMat* sampled, OcvMat* inputPts, int sampleSize)
    {
        if (!sampled || !inputPts) return;
        CV4D_TRY
            cv::Mat s;
            cv::randomSampling(s, M(inputPts), sampleSize, nullptr);
            M(sampled) = s;
        CV4D_CATCH
    }

    /// 按比例随机采样
    virtual void __cdecl RandomSamplingScale(OcvMat* sampled, OcvMat* inputPts, float scale)
    {
        if (!sampled || !inputPts) return;
        CV4D_TRY
            cv::Mat s;
            cv::randomSampling(s, M(inputPts), scale, nullptr);
            M(sampled) = s;
        CV4D_CATCH
    }

    /// PCA 法向估计；normals 输出 Nx3 CV_32F，curvatures 输出 Nx1 CV_32F
    /// 近邻由内部 kd-tree 计算，k = 邻居数（>= 2）
    virtual void __cdecl NormalEstimate(OcvMat* normals, OcvMat* curvatures,
                                        OcvMat* inputPts, int k)
    {
        if (!normals || !inputPts) return;
        CV4D_TRY
            cv::Mat nm, cv2;
            cv::normalEstimate(nm, cv2, M(inputPts), cv::noArray(), k);
            M(normals) = nm;
            if (curvatures) M(curvatures) = cv2;
        CV4D_CATCH
    }
};

CV4D_API OcvGeometry* __cdecl CreateOcvGeometry()
{ CV4D_TRY return new OcvGeometry(); CV4D_CATCH return nullptr; }
CV4D_API void __cdecl DestroyOcvGeometry(OcvGeometry* p) { if (p) p->DestroySelf(); }
