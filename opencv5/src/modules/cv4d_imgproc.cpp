//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_imgproc.cpp   (模块: imgproc 图像处理)
//  内容: 颜色空间、滤波、阈值、边缘、形态学、几何变换、轮廓、直方图、绘图
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/geometry.hpp>   // OpenCV 5: 轮廓/几何函数在 geometry 模块
#include <opencv2/features.hpp>   // OpenCV 5: goodFeaturesToTrack 在 features 模块

using namespace cv4d;

//------------------------------------------------------------------------------
// 颜色空间 / 类型转换
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 平滑 / 滤波
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 梯度 / 边缘
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 形态学
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 几何变换
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 轮廓
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 直方图 / 均衡化
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 霍夫变换 / 模板匹配
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 特征点检测（角点）
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 距离变换 / 连通域 / 分水岭
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 矩
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 绘图
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 其它常用
//------------------------------------------------------------------------------

// CLAHE（限制对比度自适应直方图均衡）作为一个轻量类
class OcvClahe
{
public:
    OcvClahe(double clipLimit, int tileW, int tileH)
        : p(cv::createCLAHE(clipLimit, cv::Size(tileW, tileH))) {}

    virtual void __cdecl Apply(OcvMat* src, OcvMat* dst)
    {
        if (!src || !dst || !p) return;
        CV4D_TRY p->apply(M(src), M(dst)); CV4D_CATCH
    }
    virtual void __cdecl SetClipLimit(double v) { if (p) CV4D_TRY p->setClipLimit(v); CV4D_CATCH }
    virtual void __cdecl SetTilesGridSize(int w, int h)
    { if (p) CV4D_TRY p->setTilesGridSize(cv::Size(w, h)); CV4D_CATCH }
    virtual void __cdecl CollectGarbage() { if (p) CV4D_TRY p->collectGarbage(); CV4D_CATCH }

    void __cdecl DestroySelf() { delete this; }

private:
    cv::Ptr<cv::CLAHE> p;
};

CV4D_API OcvClahe* __cdecl CreateOcvClahe(double clipLimit, int tileW, int tileH)
{
    CV4D_TRY return new OcvClahe(clipLimit, tileW, tileH); CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvClahe(OcvClahe* p)
{
    if (p) p->DestroySelf();
}

// HoughCircles 结果三分量打包、HoughLines 两分量打包，读取走 OcvFloatVector::GetAtValue

//==============================================================================
//  OcvImgProc : ImgProc 模块的纯函数集合
//    Delphi 端 OcvImgProc 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvImgProc
{
public:
    virtual int __cdecl CvtColor(OcvMat* src, OcvMat* dst, int code, int dstCn)
    {
        if (!src || !dst) return 0;
        CV4D_TRY
            cv::cvtColor(M(src), M(dst), code, dstCn);
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl ConvertScaleAbs(OcvMat* src, OcvMat* dst, double alpha, double beta)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::convertScaleAbs(M(src), M(dst), alpha, beta); CV4D_CATCH
    }
    virtual int __cdecl Threshold(OcvMat* src, OcvMat* dst, double thresh, double maxval, int type)
    {
        if (!src || !dst) return 0;
        CV4D_TRY return (int)cv::threshold(M(src), M(dst), thresh, maxval, type); CV4D_CATCH
        return 0;
    }
    virtual void __cdecl AdaptiveThreshold(OcvMat* src, OcvMat* dst, double maxValue,
                                                int adaptiveMethod, int thresholdType,
                                                int blockSize, double C
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::adaptiveThreshold(M(src), M(dst), maxValue, adaptiveMethod, thresholdType, blockSize, C);
        CV4D_CATCH
    }
    virtual void __cdecl Blur(OcvMat* src, OcvMat* dst, int ksizeW, int ksizeH)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::blur(M(src), M(dst), cv::Size(ksizeW, ksizeH)); CV4D_CATCH
    }
    virtual void __cdecl GaussianBlur(OcvMat* src, OcvMat* dst, int ksizeW, int ksizeH,
                                           double sigmaX, double sigmaY, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::GaussianBlur(M(src), M(dst), cv::Size(ksizeW, ksizeH), sigmaX, sigmaY, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl MedianBlur(OcvMat* src, OcvMat* dst, int ksize)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::medianBlur(M(src), M(dst), ksize); CV4D_CATCH
    }
    virtual void __cdecl BilateralFilter(OcvMat* src, OcvMat* dst, int d,
                                              double sigmaColor, double sigmaSpace, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::bilateralFilter(M(src), M(dst), d, sigmaColor, sigmaSpace, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl BoxFilter(OcvMat* src, OcvMat* dst, int ddepth,
                                        int ksizeW, int ksizeH, int anchorX, int anchorY,
                                        int normalize, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::boxFilter(M(src), M(dst), ddepth, cv::Size(ksizeW, ksizeH),
                          cv::Point(anchorX, anchorY), normalize != 0, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl Filter2D(OcvMat* src, OcvMat* dst, int ddepth, OcvMat* kernel,
                                       int anchorX, int anchorY, double delta, int borderType
    )
    {
        if (!src || !dst || !kernel) return;
        CV4D_TRY
            cv::filter2D(M(src), M(dst), ddepth, M(kernel), cv::Point(anchorX, anchorY), delta, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl SepFilter2D(OcvMat* src, OcvMat* dst, int ddepth,
                                          OcvMat* kernelX, OcvMat* kernelY, int anchorX, int anchorY,
                                          double delta, int borderType
    )
    {
        if (!src || !dst || !kernelX || !kernelY) return;
        CV4D_TRY
            cv::sepFilter2D(M(src), M(dst), ddepth, M(kernelX), M(kernelY),
                            cv::Point(anchorX, anchorY), delta, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl Sobel(OcvMat* src, OcvMat* dst, int ddepth, int dx, int dy,
                                    int ksize, double scale, double delta, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::Sobel(M(src), M(dst), ddepth, dx, dy, ksize, scale, delta, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl Scharr(OcvMat* src, OcvMat* dst, int ddepth, int dx, int dy,
                                     double scale, double delta, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::Scharr(M(src), M(dst), ddepth, dx, dy, scale, delta, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl Laplacian(OcvMat* src, OcvMat* dst, int ddepth, int ksize,
                                        double scale, double delta, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::Laplacian(M(src), M(dst), ddepth, ksize, scale, delta, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl Canny(OcvMat* src, OcvMat* edges, double threshold1, double threshold2,
                                    int apertureSize, int L2gradient
    )
    {
        if (!src || !edges) return;
        CV4D_TRY
            cv::Canny(M(src), M(edges), threshold1, threshold2, apertureSize, L2gradient != 0);
        CV4D_CATCH
    }
    virtual OcvMat* __cdecl GetStructuringElement(int shape, int ksizeW, int ksizeH)
    {
        CV4D_TRY
            return Wrap(cv::getStructuringElement(shape, cv::Size(ksizeW, ksizeH)));
        CV4D_CATCH
        return nullptr;
    }
    virtual void __cdecl Erode(OcvMat* src, OcvMat* dst, OcvMat* kernel,
                                    int anchorX, int anchorY, int iterations, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::erode(M(src), M(dst), kernel ? M(kernel) : cv::noArray(),
                      cv::Point(anchorX, anchorY), iterations, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl Dilate(OcvMat* src, OcvMat* dst, OcvMat* kernel,
                                     int anchorX, int anchorY, int iterations, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::dilate(M(src), M(dst), kernel ? M(kernel) : cv::noArray(),
                       cv::Point(anchorX, anchorY), iterations, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl MorphologyEx(OcvMat* src, OcvMat* dst, int op, OcvMat* kernel,
                                           int anchorX, int anchorY, int iterations, int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::morphologyEx(M(src), M(dst), op, kernel ? M(kernel) : cv::noArray(),
                             cv::Point(anchorX, anchorY), iterations, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl Resize(OcvMat* src, OcvMat* dst, int dsizeW, int dsizeH,
                                     double fx, double fy, int interpolation
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::resize(M(src), M(dst), cv::Size(dsizeW, dsizeH), fx, fy, interpolation);
        CV4D_CATCH
    }
    virtual void __cdecl WarpAffine(OcvMat* src, OcvMat* dst, OcvMat* m, int dsizeW, int dsizeH,
                                         int flags, int borderMode, double border0, double border1,
                                         double border2, double border3
    )
    {
        if (!src || !dst || !m) return;
        CV4D_TRY
            cv::warpAffine(M(src), M(dst), M(m), cv::Size(dsizeW, dsizeH), flags, borderMode,
                           cv::Scalar(border0, border1, border2, border3));
        CV4D_CATCH
    }
    virtual void __cdecl WarpPerspective(OcvMat* src, OcvMat* dst, OcvMat* m,
                                              int dsizeW, int dsizeH, int flags, int borderMode,
                                              double border0, double border1, double border2, double border3
    )
    {
        if (!src || !dst || !m) return;
        CV4D_TRY
            cv::warpPerspective(M(src), M(dst), M(m), cv::Size(dsizeW, dsizeH), flags, borderMode,
                                cv::Scalar(border0, border1, border2, border3));
        CV4D_CATCH
    }
    virtual OcvMat* __cdecl GetRotationMatrix2D(double centerX, double centerY,
                                                     double angle, double scale
    )
    {
        CV4D_TRY
            return Wrap(cv::getRotationMatrix2D(cv::Point2f((float)centerX, (float)centerY), angle, scale));
        CV4D_CATCH
        return nullptr;
    }
    virtual void __cdecl InvertAffineTransform(OcvMat* m, OcvMat* dst)
    {
        if (!m || !dst) return;
        CV4D_TRY cv::invertAffineTransform(M(m), M(dst)); CV4D_CATCH
    }
    virtual void __cdecl Remap(OcvMat* src, OcvMat* dst, OcvMat* map1, OcvMat* map2,
                                    int interpolation, int borderMode,
                                    double border0, double border1, double border2, double border3
    )
    {
        if (!src || !dst || !map1) return;
        CV4D_TRY
            cv::remap(M(src), M(dst), M(map1), map2 ? M(map2) : cv::noArray(), interpolation, borderMode,
                      cv::Scalar(border0, border1, border2, border3));
        CV4D_CATCH
    }
    virtual void __cdecl PyrDown(OcvMat* src, OcvMat* dst, int dstW, int dstH, int borderType)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::pyrDown(M(src), M(dst), cv::Size(dstW, dstH), borderType); CV4D_CATCH
    }
    virtual void __cdecl PyrUp(OcvMat* src, OcvMat* dst, int dstW, int dstH, int borderType)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::pyrUp(M(src), M(dst), cv::Size(dstW, dstH), borderType); CV4D_CATCH
    }
    virtual void __cdecl CopyMakeBorder(OcvMat* src, OcvMat* dst,
                                             int top, int bottom, int left, int right,
                                             int borderType, double v0, double v1, double v2, double v3
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::copyMakeBorder(M(src), M(dst), top, bottom, left, right, borderType,
                               cv::Scalar(v0, v1, v2, v3));
        CV4D_CATCH
    }
    virtual void __cdecl Transpose(OcvMat* src, OcvMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::transpose(M(src), M(dst)); CV4D_CATCH
    }
    virtual void __cdecl Flip(OcvMat* src, OcvMat* dst, int flipCode)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::flip(M(src), M(dst), flipCode); CV4D_CATCH
    }
    virtual void __cdecl FindContours(OcvMat* image, OcvMat* mask, OcvContours* contours,
                                           OcvMat* hierarchy, int mode, int method,
                                           int offsetX, int offsetY
    )
    {
        OcvMat* src = mask ? mask : image;
        if (!src || !contours) return;
        CV4D_TRY
            cv::findContours(M(src), contours->c,
                             hierarchy ? M(hierarchy) : cv::noArray(),
                             mode, method, cv::Point(offsetX, offsetY));
        CV4D_CATCH
    }
    virtual void __cdecl DrawContours(OcvMat* image, OcvContours* contours, int contourIdx,
                                           double b, double g, double r, double a,
                                           int thickness, int lineType, OcvMat* hierarchy,
                                           int maxLevel, int offsetX, int offsetY
    )
    {
        if (!image || !contours) return;
        CV4D_TRY
            cv::drawContours(M(image), contours->c, contourIdx, cv::Scalar(b, g, r, a),
                             thickness, lineType, hierarchy ? M(hierarchy) : cv::noArray(),
                             maxLevel, cv::Point(offsetX, offsetY));
        CV4D_CATCH
    }
    virtual double __cdecl ContourArea(OcvContours* contours, int index, int oriented)
    {
        if (!contours || index < 0 || index >= (int)contours->c.size()) return 0;
        CV4D_TRY return cv::contourArea(contours->c[index], oriented != 0); CV4D_CATCH
        return 0;
    }
    virtual double __cdecl ArcLength(OcvContours* contours, int index, int closed)
    {
        if (!contours || index < 0 || index >= (int)contours->c.size()) return 0;
        CV4D_TRY return cv::arcLength(contours->c[index], closed != 0); CV4D_CATCH
        return 0;
    }
    virtual void __cdecl ApproxPolyDP(OcvContours* contours, int index,
                                           OcvPointVector* approx, double epsilon, int closed
    )
    {
        if (!contours || !approx || index < 0 || index >= (int)contours->c.size()) return;
        CV4D_TRY
            std::vector<cv::Point> out;
            cv::approxPolyDP(contours->c[index], out, epsilon, closed != 0);
            approx->v.clear();
            approx->v.reserve(out.size());
            for (size_t i = 0; i < out.size(); ++i) approx->v.push_back(From(out[i]));
        CV4D_CATCH
    }
    virtual int __cdecl IsContourConvex(OcvContours* contours, int index)
    {
        if (!contours || index < 0 || index >= (int)contours->c.size()) return 0;
        CV4D_TRY return cv::isContourConvex(contours->c[index]) ? 1 : 0; CV4D_CATCH
        return 0;
    }
    virtual void __cdecl ConvexHull(OcvContours* contours, int index,
                                         OcvPointVector* hull, int clockwise, int returnPoints
    )
    {
        if (!contours || !hull || index < 0 || index >= (int)contours->c.size()) return;
        CV4D_TRY
            std::vector<cv::Point> out;
            cv::convexHull(contours->c[index], out, clockwise != 0, returnPoints != 0);
            hull->v.clear();
            hull->v.reserve(out.size());
            for (size_t i = 0; i < out.size(); ++i) hull->v.push_back(From(out[i]));
        CV4D_CATCH
    }
    virtual int __cdecl BoundingRect(OcvContours* contours, int index, OcvRect* outRect)
    {
        if (!contours || index < 0 || index >= (int)contours->c.size()) return 0;
        CV4D_TRY
            cv::Rect r = cv::boundingRect(contours->c[index]);
            if (outRect) *outRect = From(r);
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl MinAreaRect(OcvContours* contours, int index, OcvRotatedRect* outRect)
    {
        if (!contours || index < 0 || index >= (int)contours->c.size()) return 0;
        CV4D_TRY
            cv::RotatedRect r = cv::minAreaRect(contours->c[index]);
            if (outRect) *outRect = From(r);
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl MinEnclosingCircle(OcvContours* contours, int index,
                                                OcvPoint2f* center, float* radius
    )
    {
        if (!contours || index < 0 || index >= (int)contours->c.size()) return 0;
        CV4D_TRY
            cv::Point2f c;
            float rad = 0;
            cv::minEnclosingCircle(contours->c[index], c, rad);
            if (center) *center = From(c);
            if (radius) *radius = rad;
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual double __cdecl MatchShapes(OcvContours* a, int ia, OcvContours* b, int ib, int method,
                                            double parameter
    )
    {
        if (!a || !b || ia < 0 || ia >= (int)a->c.size() || ib < 0 || ib >= (int)b->c.size()) return 0;
        CV4D_TRY
            return cv::matchShapes(a->c[ia], b->c[ib], method, parameter);
        CV4D_CATCH
        return 0;
    }
    virtual double __cdecl PointPolygonTest(OcvContours* contours, int index,
                                                 double x, double y, int measureDist
    )
    {
        if (!contours || index < 0 || index >= (int)contours->c.size()) return 0;
        CV4D_TRY
            return cv::pointPolygonTest(contours->c[index], cv::Point2f((float)x, (float)y),
                                        measureDist != 0);
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl EqualizeHist(OcvMat* src, OcvMat* dst)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::equalizeHist(M(src), M(dst)); CV4D_CATCH
    }
    virtual void __cdecl CalcHist(OcvMat* src, OcvMat* mask, OcvMat* hist,
                                       int channel, int histSize, double rangeMin, double rangeMax,
                                       int accumulate
    )
    {
        if (!src || !hist) return;
        CV4D_TRY
            int channels[1] = { channel };
            int histSizes[1] = { histSize };
            float range[2] = { (float)rangeMin, (float)rangeMax };
            const float* ranges[1] = { range };
            cv::calcHist(&M(src), 1, channels, mask ? M(mask) : cv::noArray(),
                         M(hist), 1, histSizes, ranges, true, accumulate != 0);
        CV4D_CATCH
    }
    virtual void __cdecl CalcBackProject(OcvMat* src, OcvMat* hist, OcvMat* dst,
                                              int channel, double rangeMin, double rangeMax, double scale
    )
    {
        if (!src || !hist || !dst) return;
        CV4D_TRY
            int channels[1] = { channel };
            float range[2] = { (float)rangeMin, (float)rangeMax };
            const float* ranges[1] = { range };
            cv::calcBackProject(&M(src), 1, channels, M(hist), M(dst), ranges, scale);
        CV4D_CATCH
    }
    virtual void __cdecl NormalizeHist(OcvMat* hist, double alpha, double beta)
    {
        if (!hist) return;
        CV4D_TRY cv::normalize(M(hist), M(hist), alpha, beta, cv::NORM_MINMAX, -1, cv::noArray()); CV4D_CATCH
    }
    virtual int __cdecl HoughLines(OcvMat* src, OcvFloatVector* lines,
                                        double rho, double theta, int threshold,
                                        double srn, double stn,
                                        double minTheta, double maxTheta
    )
    {
        if (!src || !lines) return 0;
        CV4D_TRY
            std::vector<cv::Vec2f> out;
            cv::HoughLines(M(src), out, rho, theta, threshold, srn, stn, minTheta, maxTheta);
            lines->v.clear();
            lines->v.reserve(out.size() * 2);
            for (size_t i = 0; i < out.size(); ++i)
            {
                lines->v.push_back(out[i][0]);
                lines->v.push_back(out[i][1]);
            }
            return (int)out.size();
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl HoughLinesP(OcvMat* src, OcvIntVector* lines,
                                         double rho, double theta, int threshold,
                                         double minLineLength, double maxLineGap
    )
    {
        if (!src || !lines) return 0;
        CV4D_TRY
            std::vector<cv::Vec4i> out;
            cv::HoughLinesP(M(src), out, rho, theta, threshold, minLineLength, maxLineGap);
            lines->v.clear();
            lines->v.reserve(out.size() * 4);
            for (size_t i = 0; i < out.size(); ++i)
                for (int k = 0; k < 4; ++k)
                    lines->v.push_back(out[i][k]);
            return (int)out.size();
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl HoughCircles(OcvMat* src, OcvFloatVector* circles, int method,
                                          double dp, double minDist,
                                          double param1, double param2,
                                          int minRadius, int maxRadius
    )
    {
        if (!src || !circles) return 0;
        CV4D_TRY
            std::vector<cv::Vec3f> out;
            cv::HoughCircles(M(src), out, method, dp, minDist, param1, param2, minRadius, maxRadius);
            circles->v.clear();
            circles->v.reserve(out.size() * 3);
            for (size_t i = 0; i < out.size(); ++i)
                for (int k = 0; k < 3; ++k)
                    circles->v.push_back(out[i][k]);
            return (int)out.size();
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl MatchTemplate(OcvMat* image, OcvMat* templ, OcvMat* result, int method,
                                            OcvMat* mask
    )
    {
        if (!image || !templ || !result) return;
        CV4D_TRY
            cv::matchTemplate(M(image), M(templ), M(result), method, mask ? M(mask) : cv::noArray());
        CV4D_CATCH
    }
    virtual int __cdecl GoodFeaturesToTrack(OcvMat* image, OcvPointVector* corners,
                                                 int maxCorners, double qualityLevel,
                                                 double minDistance, OcvMat* mask,
                                                 int blockSize, int useHarrisDetector,
                                                 double k
    )
    {
        if (!image || !corners) return 0;
        CV4D_TRY
            std::vector<cv::Point2f> out;
            cv::goodFeaturesToTrack(M(image), out, maxCorners, qualityLevel, minDistance,
                                    mask ? M(mask) : cv::noArray(), blockSize,
                                    useHarrisDetector != 0, k);
            corners->v.clear();
            corners->v.reserve(out.size());
            for (size_t i = 0; i < out.size(); ++i)
            {
                OcvPoint p; p.x = cvRound(out[i].x); p.y = cvRound(out[i].y);
                corners->v.push_back(p);
            }
            return (int)out.size();
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl CornerHarris(OcvMat* src, OcvMat* dst, int blockSize, int ksize, double k,
                                           int borderType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::cornerHarris(M(src), M(dst), blockSize, ksize, k, borderType);
        CV4D_CATCH
    }
    virtual void __cdecl CornerSubPix(OcvMat* image, OcvPoint2fVector* corners,
                                           int winW, int winH, int maxCount, double epsilon
    )
    {
        if (!image || !corners || corners->v.empty()) return;
        CV4D_TRY
            std::vector<cv::Point2f> pts;
            pts.reserve(corners->v.size());
            for (size_t i = 0; i < corners->v.size(); ++i) pts.push_back(To(corners->v[i]));
            cv::cornerSubPix(M(image), pts, cv::Size(winW, winH), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                              maxCount, epsilon));
            corners->v.clear();
            for (size_t i = 0; i < pts.size(); ++i) corners->v.push_back(From(pts[i]));
        CV4D_CATCH
    }
    virtual void __cdecl DistanceTransform(OcvMat* src, OcvMat* dst, int distanceType,
                                                int maskSize, int dstType
    )
    {
        if (!src || !dst) return;
        CV4D_TRY
            cv::distanceTransform(M(src), M(dst), distanceType, maskSize, dstType);
        CV4D_CATCH
    }
    virtual int __cdecl ConnectedComponents(OcvMat* image, OcvMat* labels,
                                                 int connectivity, int ltype
    )
    {
        if (!image || !labels) return 0;
        CV4D_TRY
            return cv::connectedComponents(M(image), M(labels), connectivity, ltype);
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl ConnectedComponentsWithStats(OcvMat* image, OcvMat* labels,
                                                          OcvMat* stats, OcvMat* centroids,
                                                          int connectivity, int ltype
    )
    {
        if (!image || !labels || !stats || !centroids) return 0;
        CV4D_TRY
            return cv::connectedComponentsWithStats(M(image), M(labels), M(stats), M(centroids),
                                                    connectivity, ltype);
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl Watershed(OcvMat* image, OcvMat* markers)
    {
        if (!image || !markers) return;
        CV4D_TRY cv::watershed(M(image), M(markers)); CV4D_CATCH
    }
    virtual void __cdecl GrabCut(OcvMat* img, OcvMat* mask, int rectX, int rectY,
                                      int rectW, int rectH, OcvMat* bgdModel, OcvMat* fgdModel,
                                      int iterCount, int mode
    )
    {
        if (!img || !mask) return;
        CV4D_TRY
            cv::grabCut(M(img), M(mask), cv::Rect(rectX, rectY, rectW, rectH),
                        bgdModel ? M(bgdModel) : cv::noArray(),
                        fgdModel ? M(fgdModel) : cv::noArray(), iterCount, mode);
        CV4D_CATCH
    }
    virtual int __cdecl Moments(OcvMat* src, int binaryImage, OcvMoments* out)
    {
        if (!src || !out) return 0;
        CV4D_TRY
            *out = From(cv::moments(M(src), binaryImage != 0));
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl HuMoments(const OcvMoments* m, OcvMat* hu)
    {
        if (!m || !hu) return;
        CV4D_TRY
            cv::Moments mm;
            std::memcpy(&mm, m, sizeof(mm));
            cv::HuMoments(mm, M(hu));
        CV4D_CATCH
    }
    virtual void __cdecl Line(OcvMat* img, int x1, int y1, int x2, int y2,
                                   double b, double g, double r, double a,
                                   int thickness, int lineType, int shift
    )
    {
        if (!img) return;
        CV4D_TRY
            cv::line(M(img), cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(b, g, r, a),
                     thickness, lineType, shift);
        CV4D_CATCH
    }
    virtual void __cdecl ArrowedLine(OcvMat* img, int x1, int y1, int x2, int y2,
                                          double b, double g, double r, double a,
                                          int thickness, int lineType, int shift, double tipLength
    )
    {
        if (!img) return;
        CV4D_TRY
            cv::arrowedLine(M(img), cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(b, g, r, a),
                            thickness, lineType, shift, tipLength);
        CV4D_CATCH
    }
    virtual void __cdecl Rectangle(OcvMat* img, int x, int y, int w, int h,
                                        double b, double g, double r, double a,
                                        int thickness, int lineType, int shift
    )
    {
        if (!img) return;
        CV4D_TRY
            cv::rectangle(M(img), cv::Rect(x, y, w, h), cv::Scalar(b, g, r, a), thickness, lineType, shift);
        CV4D_CATCH
    }
    virtual void __cdecl Circle(OcvMat* img, int cx, int cy, int radius,
                                     double b, double g, double r, double a,
                                     int thickness, int lineType, int shift
    )
    {
        if (!img) return;
        CV4D_TRY
            cv::circle(M(img), cv::Point(cx, cy), radius, cv::Scalar(b, g, r, a),
                       thickness, lineType, shift);
        CV4D_CATCH
    }
    virtual void __cdecl Ellipse(OcvMat* img, int cx, int cy, int axesW, int axesH,
                                      double angle, double startAngle, double endAngle,
                                      double b, double g, double r, double a,
                                      int thickness, int lineType, int shift
    )
    {
        if (!img) return;
        CV4D_TRY
            cv::ellipse(M(img), cv::Point(cx, cy), cv::Size(axesW, axesH), angle,
                        startAngle, endAngle, cv::Scalar(b, g, r, a), thickness, lineType, shift);
        CV4D_CATCH
    }
    virtual void __cdecl Polylines(OcvMat* img, OcvPointVector* points, int closed,
                                        double b, double g, double r, double a,
                                        int thickness, int lineType, int shift
    )
    {
        if (!img || !points || points->v.empty()) return;
        CV4D_TRY
            std::vector<cv::Point> pts;
            pts.reserve(points->v.size());
            for (size_t i = 0; i < points->v.size(); ++i) pts.push_back(To(points->v[i]));
            const cv::Point* ppts[1] = { pts.data() };
            int counts[1] = { (int)pts.size() };
            cv::polylines(M(img), ppts, counts, 1, closed != 0, cv::Scalar(b, g, r, a),
                          thickness, lineType, shift);
        CV4D_CATCH
    }
    virtual void __cdecl FillPoly(OcvMat* img, OcvPointVector* points,
                                       double b, double g, double r, double a,
                                       int lineType, int shift
    )
    {
        if (!img || !points || points->v.empty()) return;
        CV4D_TRY
            std::vector<cv::Point> pts;
            pts.reserve(points->v.size());
            for (size_t i = 0; i < points->v.size(); ++i) pts.push_back(To(points->v[i]));
            const cv::Point* ppts[1] = { pts.data() };
            int counts[1] = { (int)pts.size() };
            cv::fillPoly(M(img), ppts, counts, 1, cv::Scalar(b, g, r, a), lineType, shift);
        CV4D_CATCH
    }
    virtual void __cdecl PutText(OcvMat* img, const char* text, int x, int y,
                                      int fontFace, double fontScale,
                                      double b, double g, double r, double a,
                                      int thickness, int lineType, int bottomLeftOrigin
    )
    {
        if (!img || !text) return;
        CV4D_TRY
            cv::putText(M(img), text, cv::Point(x, y), fontFace, fontScale,
                        cv::Scalar(b, g, r, a), thickness, lineType, bottomLeftOrigin != 0);
        CV4D_CATCH
    }
    virtual int __cdecl GetTextSize(const char* text, int fontFace, double fontScale,
                                         int thickness, int* baseLine,
                                         int* outWidth, int* outHeight
    )
    {
        if (!text) return 0;
        CV4D_TRY
            int bl = 0;
            cv::Size s = cv::getTextSize(text, fontFace, fontScale, thickness, &bl);
            if (baseLine) *baseLine = bl;
            if (outWidth) *outWidth = s.width;
            if (outHeight) *outHeight = s.height;
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl ApplyColorMap(OcvMat* src, OcvMat* dst, int colormap)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::applyColorMap(M(src), M(dst), colormap); CV4D_CATCH
    }
    virtual void __cdecl Integral(OcvMat* src, OcvMat* sum, OcvMat* sqsum, OcvMat* tilted)
    {
        if (!src || !sum) return;
        CV4D_TRY
            cv::integral(M(src), M(sum),
                         sqsum ? M(sqsum) : cv::noArray(),
                         tilted ? M(tilted) : cv::noArray());
        CV4D_CATCH
    }
    virtual void __cdecl Accumulate(OcvMat* src, OcvMat* dst, OcvMat* mask)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::accumulate(M(src), M(dst), mask ? M(mask) : cv::noArray()); CV4D_CATCH
    }
    virtual void __cdecl AccumulateWeighted(OcvMat* src, OcvMat* dst, double alpha, OcvMat* mask)
    {
        if (!src || !dst) return;
        CV4D_TRY cv::accumulateWeighted(M(src), M(dst), alpha, mask ? M(mask) : cv::noArray()); CV4D_CATCH
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvImgProc* __cdecl CreateOcvImgProc()
{
    static OcvImgProc* inst = new OcvImgProc();
    return inst;
}

// OcvImgProc 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvImgProc(OcvImgProc* p)
{
    (void)p;
}
