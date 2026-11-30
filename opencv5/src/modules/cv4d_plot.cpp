//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_plot.cpp   (模块: plot 曲线绘制)
//------------------------------------------------------------------------------
//  内容:
//    * OcvPlot2d —— 把一维/二维数据画成折线图（输出到 Mat）
//        所有颜色参数都用 (b, g, r) 三元组，避免跨边界传 cv::Scalar
//
//  典型用法（Delphi）:
//    p := CreateOcvPlot2d(data);        // data: N x 1 CV_32F/64F
//    p.SetPlotSize(640, 480);
//    p.SetPlotLineColor(0, 0, 255);     // 红色
//    p.SetShowGrid(1);
//    img := CreateOcvMat(0, 0, CV_8UC3);
//    p.Render(img);
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/plot.hpp>

using namespace cv4d;

class OcvPlot2d
{
public:
    cv::Ptr<cv::plot::Plot2d> p;
    // OpenCV 的 Plot2d 只接受 CV_64F；调用方给别的深度时在这里转一份并持有，
    // 保证生命周期覆盖 Plot2d 的整个使用期。
    cv::Mat holdX, holdY;

    void __cdecl DestroySelf() { delete this; }

    // ---- 坐标范围 ----
    virtual void __cdecl SetMinX(double v) { if (p) CV4D_TRY p->setMinX(v); CV4D_CATCH }
    virtual void __cdecl SetMinY(double v) { if (p) CV4D_TRY p->setMinY(v); CV4D_CATCH }
    virtual void __cdecl SetMaxX(double v) { if (p) CV4D_TRY p->setMaxX(v); CV4D_CATCH }
    virtual void __cdecl SetMaxY(double v) { if (p) CV4D_TRY p->setMaxY(v); CV4D_CATCH }

    // ---- 线条 / 颜色 ----
    virtual void __cdecl SetPlotLineWidth(int v) { if (p) CV4D_TRY p->setPlotLineWidth(v); CV4D_CATCH }
    virtual void __cdecl SetNeedPlotLine(int v)
        { if (p) CV4D_TRY p->setNeedPlotLine(v != 0); CV4D_CATCH }
    virtual void __cdecl SetPlotLineColor(double b, double g, double r)
        { if (p) CV4D_TRY p->setPlotLineColor(cv::Scalar(b, g, r)); CV4D_CATCH }
    virtual void __cdecl SetPlotBackgroundColor(double b, double g, double r)
        { if (p) CV4D_TRY p->setPlotBackgroundColor(cv::Scalar(b, g, r)); CV4D_CATCH }
    virtual void __cdecl SetPlotAxisColor(double b, double g, double r)
        { if (p) CV4D_TRY p->setPlotAxisColor(cv::Scalar(b, g, r)); CV4D_CATCH }
    virtual void __cdecl SetPlotGridColor(double b, double g, double r)
        { if (p) CV4D_TRY p->setPlotGridColor(cv::Scalar(b, g, r)); CV4D_CATCH }
    virtual void __cdecl SetPlotTextColor(double b, double g, double r)
        { if (p) CV4D_TRY p->setPlotTextColor(cv::Scalar(b, g, r)); CV4D_CATCH }

    // ---- 画布 ----
    virtual void __cdecl SetPlotSize(int w, int h) { if (p) CV4D_TRY p->setPlotSize(w, h); CV4D_CATCH }
    virtual void __cdecl SetShowGrid(int v) { if (p) CV4D_TRY p->setShowGrid(v != 0); CV4D_CATCH }
    virtual void __cdecl SetShowText(int v) { if (p) CV4D_TRY p->setShowText(v != 0); CV4D_CATCH }
    virtual void __cdecl SetGridLinesNumber(int v)
        { if (p) CV4D_TRY p->setGridLinesNumber(v); CV4D_CATCH }
    virtual void __cdecl SetInvertOrientation(int v)
        { if (p) CV4D_TRY p->setInvertOrientation(v != 0); CV4D_CATCH }
    virtual void __cdecl SetPointIdxToPrint(int v)
        { if (p) CV4D_TRY p->setPointIdxToPrint(v); CV4D_CATCH }

    /// 输出 CV_8UC3 的图
    virtual void __cdecl Render(OcvMat* plotResult)
    {
        if (!p || !plotResult) return;
        CV4D_TRY p->render(M(plotResult)); CV4D_CATCH
    }
};

CV4D_API void __cdecl DestroyOcvPlot2d(OcvPlot2d* q)
{
    if (q) q->DestroySelf();
}

/// data: N x 1 的单列数据（CV_32F / CV_64F / 整型都可以，内部自动转 CV_64F），
///       横坐标自动为 0..N-1
CV4D_API OcvPlot2d* __cdecl CreateOcvPlot2d(OcvMat* data)
{
    if (!data) return nullptr;
    CV4D_TRY
        OcvPlot2d* o = new OcvPlot2d();
        const cv::Mat& src = M(data);
        if (src.type() == CV_64F) o->holdX = src;
        else                      src.convertTo(o->holdX, CV_64F);
        o->p = cv::plot::Plot2d::create(o->holdX);
        return o;
    CV4D_CATCH
    return nullptr;
}

/// dataX / dataY: 各 N x 1，画 (x, y) 折线（同样自动转 CV_64F）
CV4D_API OcvPlot2d* __cdecl CreateOcvPlot2dXY(OcvMat* dataX, OcvMat* dataY)
{
    if (!dataX || !dataY) return nullptr;
    CV4D_TRY
        OcvPlot2d* o = new OcvPlot2d();
        const cv::Mat& sx = M(dataX);
        const cv::Mat& sy = M(dataY);
        if (sx.type() == CV_64F) o->holdX = sx; else sx.convertTo(o->holdX, CV_64F);
        if (sy.type() == CV_64F) o->holdY = sy; else sy.convertTo(o->holdY, CV_64F);
        o->p = cv::plot::Plot2d::create(o->holdX, o->holdY);
        return o;
    CV4D_CATCH
    return nullptr;
}
