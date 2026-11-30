//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_calib.cpp   (模块: calib 相机标定与 3D 视觉)
//  内容: 相机标定、去畸变、立体校正、单应矩阵、双目匹配、三维重建
//  说明: OpenCV 5 把 calib3d 拆成 calib / geometry / stereo 三个模块
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/calib.hpp>
#include <opencv2/geometry.hpp>
#include <opencv2/stereo.hpp>
#include <opencv2/imgproc.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
// 标定
//------------------------------------------------------------------------------
/// objectPoints / imagePoints: 每个元素是一幅图的点集
/// objectPoints[i] 为 N x 1 x CV_32FC3（或 N x 3 CV_32F），imagePoints 同理
  

//------------------------------------------------------------------------------
// 去畸变
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 立体视觉
//------------------------------------------------------------------------------

/// 未标定的立体校正（基于基础矩阵）

/// 视差图转三维点（CV_32FC3）

//------------------------------------------------------------------------------
// 单应 / 投影
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 双目匹配：StereoBM / StereoSGBM
//------------------------------------------------------------------------------
class OcvStereoMatcher
{
public:
    OcvStereoMatcher(const cv::Ptr<cv::StereoMatcher>& m) : matcher(m) {}

    virtual void __cdecl Compute(OcvMat* left, OcvMat* right, OcvMat* disparity)
    {
        if (!left || !right || !disparity || !matcher) return;
        CV4D_TRY matcher->compute(M(left), M(right), M(disparity)); CV4D_CATCH
    }
    virtual void __cdecl SetMinDisparity(int v) { if (matcher) CV4D_TRY matcher->setMinDisparity(v); CV4D_CATCH }
    virtual void __cdecl SetNumDisparities(int v) { if (matcher) CV4D_TRY matcher->setNumDisparities(v); CV4D_CATCH }
    virtual void __cdecl SetBlockSize(int v) { if (matcher) CV4D_TRY matcher->setBlockSize(v); CV4D_CATCH }
    virtual void __cdecl SetSpeckleWindowSize(int v) { if (matcher) CV4D_TRY matcher->setSpeckleWindowSize(v); CV4D_CATCH }
    virtual void __cdecl SetSpeckleRange(int v) { if (matcher) CV4D_TRY matcher->setSpeckleRange(v); CV4D_CATCH }
    virtual void __cdecl SetDisp12MaxDiff(int v) { if (matcher) CV4D_TRY matcher->setDisp12MaxDiff(v); CV4D_CATCH }

    // ---- 以下为后续补充：通用 Getter ----
    virtual int __cdecl GetMinDisparity() { CV4D_TRY return matcher ? matcher->getMinDisparity() : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetNumDisparities() { CV4D_TRY return matcher ? matcher->getNumDisparities() : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetBlockSize() { CV4D_TRY return matcher ? matcher->getBlockSize() : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetSpeckleWindowSize() { CV4D_TRY return matcher ? matcher->getSpeckleWindowSize() : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetSpeckleRange() { CV4D_TRY return matcher ? matcher->getSpeckleRange() : 0; CV4D_CATCH return 0; }
    virtual int __cdecl GetDisp12MaxDiff() { CV4D_TRY return matcher ? matcher->getDisp12MaxDiff() : 0; CV4D_CATCH return 0; }

    // ---- StereoSGBM 专有 ----
    virtual int __cdecl GetPreFilterCap()
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      return m.empty() ? 0 : m->getPreFilterCap(); CV4D_CATCH return 0; }
    virtual void __cdecl SetPreFilterCap(int v)
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      if (!m.empty()) m->setPreFilterCap(v); CV4D_CATCH }

    virtual int __cdecl GetUniquenessRatio()
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      return m.empty() ? 0 : m->getUniquenessRatio(); CV4D_CATCH return 0; }
    virtual void __cdecl SetUniquenessRatio(int v)
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      if (!m.empty()) m->setUniquenessRatio(v); CV4D_CATCH }

    virtual int __cdecl GetP1()
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      return m.empty() ? 0 : m->getP1(); CV4D_CATCH return 0; }
    virtual void __cdecl SetP1(int v)
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      if (!m.empty()) m->setP1(v); CV4D_CATCH }

    virtual int __cdecl GetP2()
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      return m.empty() ? 0 : m->getP2(); CV4D_CATCH return 0; }
    virtual void __cdecl SetP2(int v)
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      if (!m.empty()) m->setP2(v); CV4D_CATCH }

    virtual int __cdecl GetMode()
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      return m.empty() ? 0 : m->getMode(); CV4D_CATCH return 0; }
    virtual void __cdecl SetMode(int v)
    { CV4D_TRY cv::Ptr<cv::StereoSGBM> m = matcher.dynamicCast<cv::StereoSGBM>();
      if (!m.empty()) m->setMode(v); CV4D_CATCH }

    // ---- StereoBM 专有 ----
    virtual int __cdecl GetPreFilterType()
    { CV4D_TRY cv::Ptr<cv::StereoBM> m = matcher.dynamicCast<cv::StereoBM>();
      return m.empty() ? 0 : m->getPreFilterType(); CV4D_CATCH return 0; }
    virtual void __cdecl SetPreFilterType(int v)
    { CV4D_TRY cv::Ptr<cv::StereoBM> m = matcher.dynamicCast<cv::StereoBM>();
      if (!m.empty()) m->setPreFilterType(v); CV4D_CATCH }

    virtual int __cdecl GetPreFilterSize()
    { CV4D_TRY cv::Ptr<cv::StereoBM> m = matcher.dynamicCast<cv::StereoBM>();
      return m.empty() ? 0 : m->getPreFilterSize(); CV4D_CATCH return 0; }
    virtual void __cdecl SetPreFilterSize(int v)
    { CV4D_TRY cv::Ptr<cv::StereoBM> m = matcher.dynamicCast<cv::StereoBM>();
      if (!m.empty()) m->setPreFilterSize(v); CV4D_CATCH }

    virtual int __cdecl GetTextureThreshold()
    { CV4D_TRY cv::Ptr<cv::StereoBM> m = matcher.dynamicCast<cv::StereoBM>();
      return m.empty() ? 0 : m->getTextureThreshold(); CV4D_CATCH return 0; }
    virtual void __cdecl SetTextureThreshold(int v)
    { CV4D_TRY cv::Ptr<cv::StereoBM> m = matcher.dynamicCast<cv::StereoBM>();
      if (!m.empty()) m->setTextureThreshold(v); CV4D_CATCH }

    virtual int __cdecl GetSmallerBlockSize()
    { CV4D_TRY cv::Ptr<cv::StereoBM> m = matcher.dynamicCast<cv::StereoBM>();
      return m.empty() ? 0 : m->getSmallerBlockSize(); CV4D_CATCH return 0; }
    virtual void __cdecl SetSmallerBlockSize(int v)
    { CV4D_TRY cv::Ptr<cv::StereoBM> m = matcher.dynamicCast<cv::StereoBM>();
      if (!m.empty()) m->setSmallerBlockSize(v); CV4D_CATCH }

    void __cdecl DestroySelf() { delete this; }

private:
    cv::Ptr<cv::StereoMatcher> matcher;
};

CV4D_API OcvStereoMatcher* __cdecl CreateOcvStereoBM(int numDisparities, int blockSize)
{
    CV4D_TRY
        cv::Ptr<cv::StereoBM> m = cv::StereoBM::create(numDisparities, blockSize);
        return new OcvStereoMatcher(m);
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvStereoMatcher* __cdecl CreateOcvStereoSGBM(int minDisparity, int numDisparities,
                                                       int blockSize, int p1, int p2,
                                                       int disp12MaxDiff, int preFilterCap,
                                                       int uniquenessRatio, int speckleWindowSize,
                                                       int speckleRange, int mode)
{
    CV4D_TRY
        cv::Ptr<cv::StereoSGBM> m = cv::StereoSGBM::create(
            minDisparity, numDisparities, blockSize, p1, p2, disp12MaxDiff, preFilterCap,
            uniquenessRatio, speckleWindowSize, speckleRange, mode);
        return new OcvStereoMatcher(m);
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvStereoMatcher(OcvStereoMatcher* p)
{
    if (p) p->DestroySelf();
}

//==============================================================================
//  OcvCalib3D : Calib 模块的纯函数集合
//    Delphi 端 OcvCalib3D 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvCalib3D
{
public:
    virtual double __cdecl CalibrateCamera(OcvMatVector* objectPoints, OcvMatVector* imagePoints,
                                              int imageW, int imageH,
                                              OcvMat* cameraMatrix, OcvMat* distCoeffs,
                                              OcvMatVector* rvecs, OcvMatVector* tvecs,
                                              int flags, int maxCount, double epsilon
    )
    {
        if (!objectPoints || !imagePoints || !cameraMatrix || !distCoeffs) return -1;
        CV4D_TRY
            std::vector<cv::Mat> objV, imgV, rv, tv;
            for (size_t i = 0; i < objectPoints->v.size(); ++i) objV.push_back(objectPoints->v[i]->Native());
            for (size_t i = 0; i < imagePoints->v.size(); ++i) imgV.push_back(imagePoints->v[i]->Native());

            double rms = cv::calibrateCamera(objV, imgV, cv::Size(imageW, imageH),
                                             M(cameraMatrix), M(distCoeffs),
                                             rv, tv, flags,
                                             cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                                              maxCount, epsilon));
            if (rvecs)
            {
                for (size_t i = 0; i < rvecs->v.size(); ++i) delete rvecs->v[i];
                rvecs->v.clear();
                for (size_t i = 0; i < rv.size(); ++i) rvecs->v.push_back(new OcvMat(rv[i]));
            }
            if (tvecs)
            {
                for (size_t i = 0; i < tvecs->v.size(); ++i) delete tvecs->v[i];
                tvecs->v.clear();
                for (size_t i = 0; i < tv.size(); ++i) tvecs->v.push_back(new OcvMat(tv[i]));
            }
            return rms;
        CV4D_CATCH
        return -1;
    }
    virtual int __cdecl InitCameraMatrix2D(OcvMatVector* objectPoints, OcvMatVector* imagePoints,
                                              int imageW, int imageH, double aspectRatio,
                                              OcvMat* cameraMatrix
    )
    {
        if (!objectPoints || !imagePoints || !cameraMatrix) return 0;
        CV4D_TRY
            std::vector<cv::Mat> objV, imgV;
            for (size_t i = 0; i < objectPoints->v.size(); ++i) objV.push_back(objectPoints->v[i]->Native());
            for (size_t i = 0; i < imagePoints->v.size(); ++i) imgV.push_back(imagePoints->v[i]->Native());
            M(cameraMatrix) = cv::initCameraMatrix2D(objV, imgV, cv::Size(imageW, imageH), aspectRatio);
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl Undistort(OcvMat* src, OcvMat* dst, OcvMat* cameraMatrix,
                                      OcvMat* distCoeffs, OcvMat* newCameraMatrix
    )
    {
        if (!src || !dst || !cameraMatrix || !distCoeffs) return;
        CV4D_TRY
            cv::undistort(M(src), M(dst), M(cameraMatrix), M(distCoeffs),
                          newCameraMatrix ? M(newCameraMatrix) : cv::noArray());
        CV4D_CATCH
    }
    virtual void __cdecl InitUndistortRectifyMap(OcvMat* cameraMatrix, OcvMat* distCoeffs,
                                                    OcvMat* r, OcvMat* newCameraMatrix,
                                                    int sizeW, int sizeH, int m1type,
                                                    OcvMat* map1, OcvMat* map2
    )
    {
        if (!cameraMatrix || !distCoeffs || !map1 || !map2) return;
        CV4D_TRY
            cv::initUndistortRectifyMap(M(cameraMatrix), M(distCoeffs),
                                        r ? M(r) : cv::noArray(),
                                        newCameraMatrix ? M(newCameraMatrix) : cv::noArray(),
                                        cv::Size(sizeW, sizeH), m1type, M(map1), M(map2));
        CV4D_CATCH
    }
    virtual double __cdecl StereoCalibrate(OcvMatVector* objectPoints,
                                              OcvMatVector* imagePoints1,
                                              OcvMatVector* imagePoints2,
                                              OcvMat* cameraMatrix1, OcvMat* distCoeffs1,
                                              OcvMat* cameraMatrix2, OcvMat* distCoeffs2,
                                              int imageW, int imageH,
                                              OcvMat* r, OcvMat* t, OcvMat* e, OcvMat* f,
                                              int flags, int maxCount, double epsilon
    )
    {
        if (!objectPoints || !imagePoints1 || !imagePoints2) return -1;
        CV4D_TRY
            std::vector<cv::Mat> objV, img1, img2;
            for (size_t i = 0; i < objectPoints->v.size(); ++i) objV.push_back(objectPoints->v[i]->Native());
            for (size_t i = 0; i < imagePoints1->v.size(); ++i) img1.push_back(imagePoints1->v[i]->Native());
            for (size_t i = 0; i < imagePoints2->v.size(); ++i) img2.push_back(imagePoints2->v[i]->Native());
            return cv::stereoCalibrate(objV, img1, img2,
                                       M(cameraMatrix1), M(distCoeffs1),
                                       M(cameraMatrix2), M(distCoeffs2),
                                       cv::Size(imageW, imageH),
                                       M(r), M(t), M(e), M(f), flags,
                                       cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                                        maxCount, epsilon));
        CV4D_CATCH
        return -1;
    }
    virtual void __cdecl StereoRectify(OcvMat* cameraMatrix1, OcvMat* distCoeffs1,
                                          OcvMat* cameraMatrix2, OcvMat* distCoeffs2,
                                          int imageW, int imageH, OcvMat* r, OcvMat* t,
                                          OcvMat* r1, OcvMat* r2, OcvMat* p1, OcvMat* p2,
                                          OcvMat* q, int flags, double alpha,
                                          int newImageW, int newImageH
    )
    {
        if (!cameraMatrix1 || !cameraMatrix2 || !r || !t) return;
        CV4D_TRY
            cv::stereoRectify(M(cameraMatrix1), M(distCoeffs1 ? distCoeffs1 : cameraMatrix1),
                              M(cameraMatrix2), M(distCoeffs2 ? distCoeffs2 : cameraMatrix2),
                              cv::Size(imageW, imageH), M(r), M(t),
                              M(r1), M(r2), M(p1), M(p2), M(q), flags, alpha,
                              cv::Size(newImageW, newImageH));
        CV4D_CATCH
    }
    virtual int __cdecl StereoRectifyUncalibrated(OcvMat* points1, OcvMat* points2, OcvMat* f,
                                                     int imageW, int imageH,
                                                     OcvMat* h1, OcvMat* h2, double threshold
    )
    {
        if (!points1 || !points2 || !f || !h1 || !h2) return 0;
        CV4D_TRY
            return cv::stereoRectifyUncalibrated(M(points1), M(points2), M(f),
                                                 cv::Size(imageW, imageH), M(h1), M(h2), threshold) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl ReprojectImageTo3D(OcvMat* disparity, OcvMat* dst3d, OcvMat* q,
                                               int handleMissingValues, int ddepth
    )
    {
        if (!disparity || !dst3d || !q) return;
        CV4D_TRY
            cv::reprojectImageTo3D(M(disparity), M(dst3d), M(q), handleMissingValues != 0, ddepth);
        CV4D_CATCH
    }
    virtual void __cdecl FilterSpeckles(OcvMat* disparity, double newVal, int maxDiff, double maxSpeckleSize)
    {
        if (!disparity) return;
        CV4D_TRY
            cv::filterSpeckles(M(disparity), newVal, maxDiff, maxSpeckleSize);
        CV4D_CATCH
    }
    virtual int __cdecl FindHomography(OcvMat* srcPoints, OcvMat* dstPoints, OcvMat* outH,
                                          int method, double ransacReprojThreshold,
                                          OcvMat* mask, int maxIters, double confidence
    )
    {
        if (!srcPoints || !dstPoints || !outH) return 0;
        CV4D_TRY
            cv::Mat h = cv::findHomography(M(srcPoints), M(dstPoints), method, ransacReprojThreshold,
                                           mask ? M(mask) : cv::noArray(), maxIters, confidence);
            M(outH) = h;
            return h.empty() ? 0 : 1;
        CV4D_CATCH
        return 0;
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvCalib3D* __cdecl CreateOcvCalib3D()
{
    static OcvCalib3D* inst = new OcvCalib3D();
    return inst;
}

// OcvCalib3D 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvCalib3D(OcvCalib3D* p)
{
    (void)p;
}
