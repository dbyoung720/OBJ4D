//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_signal.cpp   (模块: signal 信号处理)
//------------------------------------------------------------------------------
//  说明: 本模块只有一个纯函数（无内部状态），按约定用 C 风格导出，
//        不构造纯虚类。
//        OpenCV 5.10 目前仅提供重采样（三次插值 + Kaiser 窗 FIR 滤波），
//        效果接近 scipy.signal.resample。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/signal.hpp>

using namespace cv4d;

/// 输入/输出都应是 1 通道（或多通道按列处理）的一维信号（N×1 或 1×N）
CV4D_API void __cdecl Signal_ResampleSignal(OcvMat* input, OcvMat* output,
                                            int inFreq, int outFreq)
{
    if (!input || !output) return;
    CV4D_TRY cv::signal::resampleSignal(M(input), M(output), inFreq, outFreq); CV4D_CATCH
}
