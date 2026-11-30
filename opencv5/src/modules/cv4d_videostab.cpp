//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_videostab.cpp   (模块: videostab 视频稳像)
//------------------------------------------------------------------------------
//  说明: 把一段抖动视频的每一帧"拉回"平滑轨迹。内部管线：
//          特征点检测(GFTT) -> 光流跟踪 -> RANSAC 估全局运动 -> 运动滤波 -> 补边
//        OnePass 只向前看 radius 帧，速度快但边缘更明显；
//        TwoPass 先跑一遍全局轨迹再回放，效果更好，需要先攒齐全部帧。
//
//  用法（TwoPass，效果优先）:
//    s := CreateOcvVideoStabilizer(1, 4, 15);   // 两遍 / MM_AFFINE / radius=15
//    for i := 0 to N-1 do s.AddFrame(frames[i]);
//    s.Reset;                                   // 触发第一遍
//    while s.NextFrame(dst) = 1 do ...          // 逐帧取稳像结果
//
//  注意: 帧必须是同尺寸 CV_8UC1（彩色请先转灰度）；TwoPass 必须先把帧加完再 Reset。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/videostab.hpp>
#include <opencv2/features.hpp>
#include <vector>

using namespace cv4d;

//------------------------------------------------------------------------------
//  把内存里的帧喂给 videostab 的帧源
//------------------------------------------------------------------------------
class VectorFrameSource : public cv::videostab::IFrameSource
{
public:
    std::vector<cv::Mat> frames;
    size_t pos = 0;

    void reset() override { pos = 0; }

    cv::Mat nextFrame() override
    {
        if (pos >= frames.size()) return cv::Mat();
        return frames[pos++];
    }
};

//------------------------------------------------------------------------------
//  OcvVideoStabilizer
//------------------------------------------------------------------------------
class OcvVideoStabilizer
{
public:
    cv::Ptr<VectorFrameSource> source;
    cv::Ptr<cv::videostab::OnePassStabilizer> onePass;
    cv::Ptr<cv::videostab::TwoPassStabilizer> twoPass;

    int   twoPassMode;
    int   motionModel;
    int   radius;
    float trimRatio;
    int   borderMode;
    float filterStdev;
    bool  logToStdout;
    bool  built;
    cv::Mat pending;   // Reset 里那一帧不能丢，暂存在这里，由第一次 NextFrame 交出去

    OcvVideoStabilizer(int isTwoPass, int model, int r)
        : source(cv::makePtr<VectorFrameSource>()),
          twoPassMode(isTwoPass ? 1 : 0), motionModel(model), radius(r),
          trimRatio(0.0f), borderMode(cv::BORDER_REPLICATE), filterStdev(-1.0f),
          logToStdout(false), built(false)
    {
    }

    void __cdecl DestroySelf() { delete this; }

    // ---------------- 帧输入 ----------------
    virtual void __cdecl AddFrame(OcvMat* frame)
    {
        if (!frame || M(frame).empty()) return;
        CV4D_TRY source->frames.push_back(M(frame).clone()); built = false; CV4D_CATCH
    }

    virtual void __cdecl ClearFrames()
    { CV4D_TRY source->frames.clear(); source->reset(); built = false; CV4D_CATCH }

    virtual int __cdecl GetFrameCount()
    { return (int)source->frames.size(); }

    // ---------------- 参数 ----------------
    virtual void __cdecl SetRadius(int v)      { radius = v; built = false; }
    virtual int  __cdecl GetRadius()           { return radius; }
    virtual void __cdecl SetTrimRatio(float v) { trimRatio = v; built = false; }
    virtual float __cdecl GetTrimRatio()       { return trimRatio; }
    virtual void __cdecl SetBorderMode(int v)  { borderMode = v; built = false; }
    virtual int  __cdecl GetBorderMode()       { return borderMode; }

    /// 0=MM_TRANSLATION 1=MM_TRANSLATION_AND_SCALE 2=MM_ROTATION
    /// 3=MM_SIMILARITY 4=MM_AFFINE 5=MM_HOMOGRAPHY
    virtual void __cdecl SetMotionModel(int v) { motionModel = v; built = false; }
    virtual int  __cdecl GetMotionModel()      { return motionModel; }

    /// OnePass 的高斯滤波参数：半径与标准差（stdev < 0 表示按半径自动取）
    virtual void __cdecl SetFilterParams(int r, float stdev) { radius = r; filterStdev = stdev; built = false; }

    /// 1 = 允许把进度打到控制台
    virtual void __cdecl SetLogToStdout(int v) { logToStdout = v != 0; built = false; }

    // ---------------- 运行 ----------------
    /// 重建管线（参数改动后必须调用；TwoPass 会在这里跑第一遍）
    virtual void __cdecl Reset()
    {
        CV4D_TRY
            Build();
            if (!built) return;
            source->reset();
            pending.release();
            if (twoPassMode)
            {
                // TwoPass 的第一遍是在第一次 nextFrame() 里跑的，
                // 而这次调用同时会返回第 0 帧的稳像结果 —— 不能丢，存起来。
                twoPass->reset();
                pending = twoPass->nextFrame();
            }
            else
            {
                onePass->reset();
            }
        CV4D_CATCH
    }

    /// 取下一帧稳像结果；返回 1 成功 / 0 已结束
    virtual int __cdecl NextFrame(OcvMat* dst)
    {
        if (!dst) return 0;
        CV4D_TRY
            Build();
            if (!built) return 0;
            cv::Mat f;
            if (!pending.empty()) { f = pending; pending.release(); }
            else                  f = twoPassMode ? twoPass->nextFrame() : onePass->nextFrame();
            if (f.empty()) return 0;
            M(dst) = f;
            return 1;
        CV4D_CATCH
        return 0;
    }

private:
    void Build()
    {
        if (built) return;
        built = true;

        cv::Ptr<cv::videostab::MotionEstimatorRansacL2> me =
            cv::makePtr<cv::videostab::MotionEstimatorRansacL2>(
                (cv::videostab::MotionModel)motionModel);

        cv::Ptr<cv::videostab::KeypointBasedMotionEstimator> kb =
            cv::makePtr<cv::videostab::KeypointBasedMotionEstimator>(me);
        kb->setDetector(cv::GFTTDetector::create(500, 0.01, 5));

        cv::Ptr<cv::videostab::ILog> log = logToStdout
            ? cv::Ptr<cv::videostab::ILog>(cv::makePtr<cv::videostab::LogToStdout>())
            : cv::Ptr<cv::videostab::ILog>(cv::makePtr<cv::videostab::NullLog>());

        if (twoPassMode)
        {
            twoPass = cv::makePtr<cv::videostab::TwoPassStabilizer>();
            twoPass->setFrameSource(source);
            twoPass->setMotionEstimator(kb);
            twoPass->setRadius(radius);
            twoPass->setTrimRatio(trimRatio);
            twoPass->setBorderMode(borderMode);
            twoPass->setEstimateTrimRatio(false);
            twoPass->setLog(log);
        }
        else
        {
            onePass = cv::makePtr<cv::videostab::OnePassStabilizer>();
            onePass->setFrameSource(source);
            onePass->setMotionEstimator(kb);
            onePass->setMotionFilter(
                cv::makePtr<cv::videostab::GaussianMotionFilter>(radius, filterStdev));
            onePass->setRadius(radius);
            onePass->setTrimRatio(trimRatio);
            onePass->setBorderMode(borderMode);
            onePass->setLog(log);
        }
    }
};

CV4D_API void __cdecl DestroyOcvVideoStabilizer(OcvVideoStabilizer* p) { if (p) p->DestroySelf(); }

/// isTwoPass: 1 = 两遍（效果优先），0 = 单遍（速度优先）
/// motionModel: 0=平移 1=平移+缩放 2=旋转 3=相似 4=仿射 5=单应
/// radius: 平滑窗口半径，常用 15
CV4D_API OcvVideoStabilizer* __cdecl CreateOcvVideoStabilizer(int isTwoPass, int motionModel, int radius)
{
    CV4D_TRY return new OcvVideoStabilizer(isTwoPass, motionModel, radius); CV4D_CATCH
    return nullptr;
}
