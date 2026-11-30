//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_highgui.cpp   (模块: highgui 窗口显示)
//  内容: 窗口、图像显示、键盘等待、鼠标/滚动条
//  注意: 显示窗口需要在主线程调用；waitKey 也是消息泵，必须在主线程调用。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/highgui.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
// 滚动条
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
// 鼠标回调：C 函数指针 -> Delphi 的 cdecl 过程
//   Delphi 侧: procedure MyMouse(event, x, y, flags: Integer; userdata: Pointer); cdecl;
//------------------------------------------------------------------------------
typedef void (__cdecl *OcvMouseCallback)(int event, int x, int y, int flags, void* userdata);

static OcvMouseCallback g_mouseCb = nullptr;
static void*            g_mouseUser = nullptr;

static void MouseTrampoline(int event, int x, int y, int flags, void* userdata)
{
    (void)userdata;
    if (g_mouseCb) g_mouseCb(event, x, y, flags, g_mouseUser);
}

//------------------------------------------------------------------------------
// 交互式框选（阻塞，返回 1 表示有选择）
//------------------------------------------------------------------------------

//==============================================================================
//  OcvHighGui : HighGui 模块的纯函数集合
//    Delphi 端 OcvHighGui 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvHighGui
{
public:
    virtual void __cdecl NamedWindow(const char* winname, int flags)
    {
        if (!winname) return;
        CV4D_TRY cv::namedWindow(winname, flags); CV4D_CATCH
    }
    virtual void __cdecl DestroyWindow(const char* winname)
    {
        if (!winname) return;
        CV4D_TRY cv::destroyWindow(winname); CV4D_CATCH
    }
    virtual void __cdecl DestroyAllWindows()
    {
        CV4D_TRY cv::destroyAllWindows(); CV4D_CATCH
    }
    virtual void __cdecl Imshow(const char* winname, OcvMat* mat)
    {
        if (!winname || !mat) return;
        CV4D_TRY cv::imshow(winname, M(mat)); CV4D_CATCH
    }
    virtual int __cdecl WaitKey(int delay)
    {
        CV4D_TRY return cv::waitKey(delay); CV4D_CATCH
        return -1;
    }
    virtual int __cdecl WaitKeyEx(int delay)
    {
        CV4D_TRY return cv::waitKeyEx(delay); CV4D_CATCH
        return -1;
    }
    virtual int __cdecl PollKey()
    {
        CV4D_TRY return cv::pollKey(); CV4D_CATCH
        return -1;
    }
    virtual void __cdecl ResizeWindow(const char* winname, int width, int height)
    {
        if (!winname) return;
        CV4D_TRY cv::resizeWindow(winname, width, height); CV4D_CATCH
    }
    virtual void __cdecl MoveWindow(const char* winname, int x, int y)
    {
        if (!winname) return;
        CV4D_TRY cv::moveWindow(winname, x, y); CV4D_CATCH
    }
    virtual void __cdecl SetWindowTitle(const char* winname, const char* title)
    {
        if (!winname || !title) return;
        CV4D_TRY cv::setWindowTitle(winname, title); CV4D_CATCH
    }
    virtual void __cdecl SetWindowProperty(const char* winname, int propId, double value)
    {
        if (!winname) return;
        CV4D_TRY cv::setWindowProperty(winname, propId, value); CV4D_CATCH
    }
    virtual double __cdecl GetWindowProperty(const char* winname, int propId)
    {
        if (!winname) return 0;
        CV4D_TRY return cv::getWindowProperty(winname, propId); CV4D_CATCH
        return 0;
    }
    virtual int __cdecl GetWindowImageRect(const char* winname, OcvRect* outRect)
    {
        if (!winname) return 0;
        CV4D_TRY
            cv::Rect r = cv::getWindowImageRect(winname);
            if (outRect) *outRect = From(r);
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual const char* __cdecl CurrentUIFramework()
    {
        static thread_local std::string name;
        CV4D_TRY name = cv::currentUIFramework(); CV4D_CATCH name.clear();
        return name.c_str();
    }
    virtual int __cdecl GetTrackbarPos(const char* trackbarname, const char* winname)
    {
        if (!trackbarname || !winname) return 0;
        CV4D_TRY return cv::getTrackbarPos(trackbarname, winname); CV4D_CATCH
        return 0;
    }
    virtual void __cdecl SetTrackbarPos(const char* trackbarname, const char* winname, int pos)
    {
        if (!trackbarname || !winname) return;
        CV4D_TRY cv::setTrackbarPos(trackbarname, winname, pos); CV4D_CATCH
    }
    virtual void __cdecl SetTrackbarMax(const char* trackbarname, const char* winname, int maxval)
    {
        if (!trackbarname || !winname) return;
        CV4D_TRY cv::setTrackbarMax(trackbarname, winname, maxval); CV4D_CATCH
    }
    virtual int __cdecl SetMouseCallback(const char* winname, OcvMouseCallback cb, void* userdata)
    {
        if (!winname) return 0;
        CV4D_TRY
            g_mouseCb = cb;
            g_mouseUser = userdata;
            cv::setMouseCallback(winname, cb ? MouseTrampoline : nullptr, nullptr);
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl GetMouseWheelDelta(int flags)
    {
        CV4D_TRY return cv::getMouseWheelDelta(flags); CV4D_CATCH
        return 0;
    }
    virtual int __cdecl SelectROI(const char* winname, OcvMat* img, int showCrosshair,
                                       int fromCenter, OcvRect* outRect
    )
    {
        if (!img || !outRect) return 0;
        CV4D_TRY
            cv::Rect r = winname ? cv::selectROI(winname, M(img), showCrosshair != 0, fromCenter != 0)
                                 : cv::selectROI(M(img), showCrosshair != 0, fromCenter != 0);
            *outRect = From(r);
            return (r.width > 0 && r.height > 0) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvHighGui* __cdecl CreateOcvHighGui()
{
    static OcvHighGui* inst = new OcvHighGui();
    return inst;
}

// OcvHighGui 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvHighGui(OcvHighGui* p)
{
    (void)p;
}
