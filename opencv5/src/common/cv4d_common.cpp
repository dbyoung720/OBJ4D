//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_common.cpp   (模块: common 公共单元)
//  内容: 版本信息、错误处理、容器类工厂函数
//==============================================================================
#include "ocv_common.h"

//------------------------------------------------------------------------------
// 错误处理：线程局部存储最后一条错误信息
//------------------------------------------------------------------------------
namespace cv4d {

    static thread_local std::string g_lastError;

    void SetError(const char* msg) noexcept
    {
        try { g_lastError = (msg && *msg) ? msg : "cv4d: unknown error"; }
        catch (...) { }
    }

} // namespace cv4d

using namespace cv4d;

//------------------------------------------------------------------------------
// 临时字符串：8 槽环形缓冲
//------------------------------------------------------------------------------
namespace cv4d {

    const char* TmpStr(const std::string& s) noexcept
    {
        static thread_local std::string ring[8];
        static thread_local int         idx = 0;
        try {
            std::string& slot = ring[idx];
            idx = (idx + 1) & 7;
            slot = s;
            return slot.c_str();
        } catch (...) {
            return "";
        }
    }

    const char* TmpStr(const char* s) noexcept
    {
        return TmpStr(std::string(s ? s : ""));
    }

} // namespace cv4d

CV4D_API const char* __cdecl cv4d_GetVersion()
{
    return CV_VERSION;                    // 例如 "5.1.0-dev"
}

CV4D_API const char* __cdecl cv4d_GetBuildInfo()
{
    static std::string info = cv::getBuildInformation();
    return info.c_str();
}

CV4D_API const char* __cdecl cv4d_GetLastError()
{
    return g_lastError.c_str();
}

CV4D_API void __cdecl cv4d_ClearLastError()
{
    g_lastError.clear();
}

//------------------------------------------------------------------------------
// 通用工具
//------------------------------------------------------------------------------
CV4D_API double __cdecl cv4d_GetTickCount()
{
    return static_cast<double>(cv::getTickCount());
}

CV4D_API double __cdecl cv4d_GetTickFrequency()
{
    return cv::getTickFrequency();
}

CV4D_API int __cdecl cv4d_GetNumThreads()
{
    return cv::getNumThreads();
}

CV4D_API void __cdecl cv4d_SetNumThreads(int n)
{
    CV4D_TRY
        cv::setNumThreads(n);
    CV4D_CATCH
}

// CV_8UC(n) 之类的类型构造，方便 Delphi 端动态拼接类型
CV4D_API int __cdecl cv4d_MakeType(int depth, int channels)
{
    return CV_MAKETYPE(depth, channels);
}

CV4D_API int __cdecl cv4d_TypeDepth(int type)
{
    return CV_MAT_DEPTH(type);
}

CV4D_API int __cdecl cv4d_TypeChannels(int type)
{
    return CV_MAT_CN(type);
}

//------------------------------------------------------------------------------
// 容器类工厂
//------------------------------------------------------------------------------
#define CV4D_VEC_FACTORY(Name, Cls)                                       \
    CV4D_API Cls* __cdecl Create##Name() { return new Cls(); }            \
    CV4D_API void  __cdecl Destroy##Name(Cls* p) { if (p) p->DestroySelf(); }

CV4D_VEC_FACTORY(OcvIntVector,      OcvIntVector)
CV4D_VEC_FACTORY(OcvFloatVector,    OcvFloatVector)
CV4D_VEC_FACTORY(OcvDoubleVector,   OcvDoubleVector)
CV4D_VEC_FACTORY(OcvByteVector,     OcvByteVector)
CV4D_VEC_FACTORY(OcvPointVector,    OcvPointVector)
CV4D_VEC_FACTORY(OcvPoint2fVector,  OcvPoint2fVector)
CV4D_VEC_FACTORY(OcvRectVector,     OcvRectVector)
CV4D_VEC_FACTORY(OcvKeyPointVector, OcvKeyPointVector)
CV4D_VEC_FACTORY(OcvDMatchVector,   OcvDMatchVector)
CV4D_VEC_FACTORY(OcvMatVector,      OcvMatVector)
CV4D_VEC_FACTORY(OcvContours,       OcvContours)
CV4D_VEC_FACTORY(OcvStringVector,   OcvStringVector)

#undef CV4D_VEC_FACTORY
