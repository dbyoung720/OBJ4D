//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_alphamat.cpp   (模块: alphamat 图像抠像 / alpha matte)
//------------------------------------------------------------------------------
//  说明: 本模块只有一个纯函数，按约定用 C 风格导出。
//        infoFlow 由信息流（Information Flow）方法求解 alpha 蒙版，
//        需要一张人工或自动生成的三值图（trimap）。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/alphamat.hpp>

using namespace cv4d;

/// image: CV_8UC3 彩色图；tmap: CV_8UC1 三值图（0 背景 / 255 前景 / 128 未知）
/// result: CV_8UC1 alpha 蒙版
CV4D_API void __cdecl Alphamat_InfoFlow(OcvMat* image, OcvMat* tmap, OcvMat* result)
{
    if (!image || !tmap || !result) return;
    CV4D_TRY cv::alphamat::infoFlow(M(image), M(tmap), M(result)); CV4D_CATCH
}
