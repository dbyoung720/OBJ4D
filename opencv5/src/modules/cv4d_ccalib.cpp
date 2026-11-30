//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_ccalib.cpp   (模块: ccalib 自定义标定 / 全向相机)
//------------------------------------------------------------------------------
//  说明: ccalib 有两大块：
//          CustomPattern —— 靠特征点识别自定义图案，依赖 FeatureDetector 一族，
//                           在 OpenCV 5 中这些基类已被移除，无可封装入口。
//          omnidir       —— Mei 全向相机模型（鱼眼/折反射全景），
//                           标定 / 投影 / 去畸变 / 立体校正 / 三维重建，全部是无状态函数。
//        因此这里只封装 omnidir，用 OcvCcalib 承载。
//
//  Mei 模型参数: K = [fx s cx; 0 fy cy; 0 0 1]，D = [k1 k2 p1 p2]，xi 为反射镜参数。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/ccalib.hpp>
#include <opencv2/ccalib/omnidir.hpp>

using namespace cv4d;

//==============================================================================
//  OcvCcalib : omnidir 系列纯函数
//    Delphi 端 OcvCcalib 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvCcalib
{
public:
    void __cdecl DestroySelf() { delete this; }

    /// 世界点 -> 像素；objectPoints: Nx1 CV_32FC3 或 Nx3 CV_32F
    /// xi 为标量，D 为 1x4 或 4x1；jacobian 可为 nil
    virtual void __cdecl ProjectPoints(OcvMat* objectPoints, OcvMat* imagePoints,
                                       OcvMat* rvec, OcvMat* tvec, OcvMat* K, double xi,
                                       OcvMat* D, OcvMat* jacobian)
    {
        if (!objectPoints || !imagePoints || !rvec || !tvec || !K || !D) return;
        CV4D_TRY
            cv::omnidir::projectPoints(M(objectPoints), M(imagePoints), M(rvec), M(tvec),
                                       M(K), xi, M(D),
                                       jacobian ? cv::_OutputArray(M(jacobian)) : cv::noArray());
        CV4D_CATCH
    }

    /// 像素 -> 归一化坐标；R 可为 nil（单位阵）
    virtual void __cdecl UndistortPoints(OcvMat* distorted, OcvMat* undistorted,
                                         OcvMat* K, OcvMat* D, double xi, OcvMat* R)
    {
        if (!distorted || !undistorted || !K || !D) return;
        CV4D_TRY
            cv::Mat xiMat(1, 1, CV_64F, cv::Scalar(xi));
            cv::omnidir::undistortPoints(M(distorted), M(undistorted), M(K), M(D), xiMat,
                                         R ? cv::_InputArray(M(R)) : cv::_InputArray(cv::Mat::eye(3, 3, CV_64F)));
        CV4D_CATCH
    }

    /// 生成去畸变+校正映射；flags: 0=透视 1=柱面 2=经纬 3=球极
    virtual void __cdecl InitUndistortRectifyMap(OcvMat* K, OcvMat* D, double xi,
                                                 OcvMat* R, OcvMat* P, int width, int height,
                                                 int m1type, OcvMat* map1, OcvMat* map2, int flags)
    {
        if (!K || !D || !map1 || !map2) return;
        CV4D_TRY
            cv::Mat xiMat(1, 1, CV_64F, cv::Scalar(xi));
            cv::omnidir::initUndistortRectifyMap(M(K), M(D), xiMat,
                                                 R ? cv::_InputArray(M(R)) : cv::noArray(),
                                                 P ? cv::_InputArray(M(P)) : cv::noArray(),
                                                 cv::Size(width, height), m1type,
                                                 M(map1), M(map2), flags);
        CV4D_CATCH
    }

    /// 全向图 -> 透视/柱面等；Knew 可为 nil，new_size 传 0 表示与输入同尺寸；R 可为 nil
    virtual void __cdecl UndistortImage(OcvMat* distorted, OcvMat* undistorted,
                                        OcvMat* K, OcvMat* D, double xi, int flags,
                                        OcvMat* Knew, int newWidth, int newHeight, OcvMat* R)
    {
        if (!distorted || !undistorted || !K || !D) return;
        CV4D_TRY
            cv::Mat xiMat(1, 1, CV_64F, cv::Scalar(xi));
            cv::omnidir::undistortImage(M(distorted), M(undistorted), M(K), M(D), xiMat, flags,
                                        Knew ? cv::_InputArray(M(Knew)) : cv::noArray(),
                                        cv::Size(newWidth, newHeight),
                                        R ? cv::_InputArray(M(R)) : cv::_InputArray(cv::Mat::eye(3, 3, CV_64F)));
        CV4D_CATCH
    }

    /// 标定：K / D 输出，xi 传 1x1 CV_64F (in/out)；返回重投影误差
    /// rvecs / tvecs 为每幅图的位姿（容器会先清空）
    virtual double __cdecl Calibrate(OcvMatVector* objectPoints, OcvMatVector* imagePoints,
                                     int width, int height, OcvMat* K, OcvMat* xi, OcvMat* D,
                                     OcvMatVector* rvecs, OcvMatVector* tvecs,
                                     int flags, OcvTermCriteria* criteria)
    {
        if (!objectPoints || !imagePoints || !K || !xi || !D) return -1;
        CV4D_TRY
            std::vector<cv::Mat> objV, imgV, rv, tv;
            for (size_t i = 0; i < objectPoints->v.size(); ++i) objV.push_back(objectPoints->v[i]->Native());
            for (size_t i = 0; i < imagePoints->v.size(); ++i) imgV.push_back(imagePoints->v[i]->Native());

            cv::TermCriteria tc = criteria
                ? cv::TermCriteria(criteria->type, criteria->maxCount, criteria->epsilon)
                : cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 200, 1e-8);

            double rms = cv::omnidir::calibrate(objV, imgV, cv::Size(width, height),
                                                M(K), M(xi), M(D), rv, tv, flags, tc);
            FillMatVector(rvecs, rv);
            FillMatVector(tvecs, tv);
            return rms;
        CV4D_CATCH
        return -1;
    }

    /// 双全向相机标定；rvec / tvec 是两相机之间的位姿
    virtual double __cdecl StereoCalibrate(OcvMatVector* objectPoints,
                                           OcvMatVector* imagePoints1, OcvMatVector* imagePoints2,
                                           int w1, int h1, int w2, int h2,
                                           OcvMat* K1, OcvMat* xi1, OcvMat* D1,
                                           OcvMat* K2, OcvMat* xi2, OcvMat* D2,
                                           OcvMat* rvec, OcvMat* tvec,
                                           OcvMatVector* rvecsL, OcvMatVector* tvecsL,
                                           int flags, OcvTermCriteria* criteria)
    {
        if (!objectPoints || !imagePoints1 || !imagePoints2 ||
            !K1 || !xi1 || !D1 || !K2 || !xi2 || !D2 || !rvec || !tvec) return -1;
        CV4D_TRY
            std::vector<cv::Mat> objV, ip1, ip2, rvL, tvL;
            for (size_t i = 0; i < objectPoints->v.size(); ++i) objV.push_back(objectPoints->v[i]->Native());
            for (size_t i = 0; i < imagePoints1->v.size(); ++i) ip1.push_back(imagePoints1->v[i]->Native());
            for (size_t i = 0; i < imagePoints2->v.size(); ++i) ip2.push_back(imagePoints2->v[i]->Native());

            cv::TermCriteria tc = criteria
                ? cv::TermCriteria(criteria->type, criteria->maxCount, criteria->epsilon)
                : cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 200, 1e-8);

            double rms = cv::omnidir::stereoCalibrate(objV, ip1, ip2,
                                                      cv::Size(w1, h1), cv::Size(w2, h2),
                                                      M(K1), M(xi1), M(D1),
                                                      M(K2), M(xi2), M(D2),
                                                      M(rvec), M(tvec), rvL, tvL, flags, tc);
            FillMatVector(rvecsL, rvL);
            FillMatVector(tvecsL, tvL);
            return rms;
        CV4D_CATCH
        return -1;
    }

    /// 由两相机之间的 R/T 算出两个校正旋转
    virtual void __cdecl StereoRectify(OcvMat* R, OcvMat* T, OcvMat* R1, OcvMat* R2)
    {
        if (!R || !T || !R1 || !R2) return;
        CV4D_TRY cv::omnidir::stereoRectify(M(R), M(T), M(R1), M(R2)); CV4D_CATCH
    }

    /// 双目全向三维重建；disparity/image1Rec/image2Rec 输出，pointCloud 可为 nil
    /// flags: 0=透视 2=经纬；pointType: 0=XYZ 1=XYZRGB
    virtual void __cdecl StereoReconstruct(OcvMat* image1, OcvMat* image2,
                                           OcvMat* K1, OcvMat* D1, double xi1,
                                           OcvMat* K2, OcvMat* D2, double xi2,
                                           OcvMat* R, OcvMat* T, int flag,
                                           int numDisparities, int sadWindowSize,
                                           OcvMat* disparity, OcvMat* image1Rec, OcvMat* image2Rec,
                                           int newWidth, int newHeight, OcvMat* Knew,
                                           OcvMat* pointCloud, int pointType)
    {
        if (!image1 || !image2 || !K1 || !D1 || !K2 || !D2 || !R || !T) return;
        CV4D_TRY
            cv::Mat xi1Mat(1, 1, CV_64F, cv::Scalar(xi1));
            cv::Mat xi2Mat(1, 1, CV_64F, cv::Scalar(xi2));
            cv::Mat disp, rec1, rec2, cloud;
            cv::omnidir::stereoReconstruct(M(image1), M(image2),
                                           M(K1), M(D1), xi1Mat, M(K2), M(D2), xi2Mat,
                                           M(R), M(T), flag, numDisparities, sadWindowSize,
                                           disp, rec1, rec2, cv::Size(newWidth, newHeight),
                                           Knew ? cv::_InputArray(M(Knew)) : cv::noArray(),
                                           pointCloud ? cv::_OutputArray(cloud) : cv::noArray(),
                                           pointType);
            if (disparity)  M(disparity) = disp;
            if (image1Rec)  M(image1Rec) = rec1;
            if (image2Rec)  M(image2Rec) = rec2;
            if (pointCloud) M(pointCloud) = cloud;
        CV4D_CATCH
    }

private:
    static void FillMatVector(OcvMatVector* dst, const std::vector<cv::Mat>& src)
    {
        if (!dst) return;
        for (size_t i = 0; i < dst->v.size(); ++i) delete dst->v[i];
        dst->v.clear();
        for (size_t i = 0; i < src.size(); ++i) dst->v.push_back(new OcvMat(src[i]));
    }
};

CV4D_API OcvCcalib* __cdecl CreateOcvCcalib()
{ CV4D_TRY return new OcvCcalib(); CV4D_CATCH return nullptr; }
CV4D_API void __cdecl DestroyOcvCcalib(OcvCcalib* p) { if (p) p->DestroySelf(); }
