//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_video.cpp   (模块: video 视频分析)
//  内容: 光流、目标跟踪 (CamShift/meanShift)、背景分割 (MOG2/KNN)
//==============================================================================
#include "../common/ocv_common.h"
#include "../common/ocv_bgsub.h"
#include <opencv2/video.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/video/background_segm.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
// 光流
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 目标跟踪
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 背景分割
//------------------------------------------------------------------------------
// 类定义见 common/ocv_bgsub.h（bgsegm 模块共用同一套虚表）
CV4D_API OcvBackgroundSubtractor* __cdecl CreateOcvBackgroundSubtractorMOG2(int history,
                                                                          double varThreshold,
                                                                          int detectShadows)
{
    CV4D_TRY
        return WrapSubtractor(
            cv::createBackgroundSubtractorMOG2(history, varThreshold, detectShadows != 0));
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvBackgroundSubtractor* __cdecl CreateOcvBackgroundSubtractorKNN(int history,
                                                                        double dist2Threshold,
                                                                        int detectShadows)
{
    CV4D_TRY
        return WrapSubtractor(
            cv::createBackgroundSubtractorKNN(history, dist2Threshold, detectShadows != 0));
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvBackgroundSubtractor(OcvBackgroundSubtractor* p)
{
    if (p) p->DestroySelf();
}

//==============================================================================
//  OcvVideo : Video 模块的纯函数集合
//    Delphi 端 OcvVideo 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvVideo
{
public:
    virtual int __cdecl CalcOpticalFlowPyrLK(OcvMat* prevImg, OcvMat* nextImg,
                                                OcvPoint2fVector* prevPts, OcvPoint2fVector* nextPts,
                                                OcvMat* status, OcvMat* err,
                                                int winW, int winH, int maxLevel,
                                                int maxCount, double epsilon,
                                                int flags, double minEigThreshold
    )
    {
        if (!prevImg || !nextImg || !prevPts) return 0;
        CV4D_TRY
            std::vector<cv::Point2f> p0, p1;
            p0.reserve(prevPts->v.size());
            for (size_t i = 0; i < prevPts->v.size(); ++i) p0.push_back(To(prevPts->v[i]));

            std::vector<unsigned char> st;
            std::vector<float> er;
            cv::calcOpticalFlowPyrLK(M(prevImg), M(nextImg), p0, p1, st, er,
                                     cv::Size(winW, winH), maxLevel,
                                     cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                                      maxCount, epsilon),
                                     flags, minEigThreshold);
            if (nextPts)
            {
                nextPts->v.clear();
                nextPts->v.reserve(p1.size());
                for (size_t i = 0; i < p1.size(); ++i) nextPts->v.push_back(From(p1[i]));
            }
            if (status)
            {
                cv::Mat m((int)st.size(), 1, CV_8UC1);
                for (size_t i = 0; i < st.size(); ++i) m.at<unsigned char>((int)i, 0) = st[i];
                M(status) = m;
            }
            if (err)
            {
                cv::Mat m((int)er.size(), 1, CV_32FC1);
                for (size_t i = 0; i < er.size(); ++i) m.at<float>((int)i, 0) = er[i];
                M(err) = m;
            }
            return (int)p1.size();
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl CalcOpticalFlowFarneback(OcvMat* prev, OcvMat* next, OcvMat* flow,
                                                     double pyrScale, int levels, int winsize,
                                                     int iterations, int polyN, double polySigma,
                                                     int flags
    )
    {
        if (!prev || !next || !flow) return;
        CV4D_TRY
            cv::calcOpticalFlowFarneback(M(prev), M(next), M(flow), pyrScale, levels, winsize,
                                         iterations, polyN, polySigma, flags);
        CV4D_CATCH
    }
    virtual int __cdecl CamShift(OcvMat* probImage, int* windowX, int* windowY,
                                    int* windowW, int* windowH,
                                    int maxCount, double epsilon, OcvRotatedRect* outRect
    )
    {
        if (!probImage || !windowX || !windowY || !windowW || !windowH) return 0;
        CV4D_TRY
            cv::Rect window(*windowX, *windowY, *windowW, *windowH);
            cv::RotatedRect r = cv::CamShift(M(probImage), window,
                                             cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                                              maxCount, epsilon));
            *windowX = window.x; *windowY = window.y;
            *windowW = window.width; *windowH = window.height;
            if (outRect) *outRect = From(r);
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl MeanShift(OcvMat* probImage, int* windowX, int* windowY,
                                     int* windowW, int* windowH, int maxCount, double epsilon
    )
    {
        if (!probImage || !windowX || !windowY || !windowW || !windowH) return 0;
        CV4D_TRY
            cv::Rect window(*windowX, *windowY, *windowW, *windowH);
            int iters = cv::meanShift(M(probImage), window,
                                      cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                                       maxCount, epsilon));
            *windowX = window.x; *windowY = window.y;
            *windowW = window.width; *windowH = window.height;
            return iters;
        CV4D_CATCH
        return 0;
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvVideo* __cdecl CreateOcvVideo()
{
    static OcvVideo* inst = new OcvVideo();
    return inst;
}

// OcvVideo 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvVideo(OcvVideo* p)
{
    (void)p;
}
