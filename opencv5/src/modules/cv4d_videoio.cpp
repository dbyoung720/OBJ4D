//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_videoio.cpp   (模块: videoio 视频读写)
//  内容: 摄像头/视频文件读取 (VideoCapture)、视频写入 (VideoWriter)
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/videoio.hpp>

using namespace cv4d;

//------------------------------------------------------------------------------
// OcvVideoCapture : cv::VideoCapture
//------------------------------------------------------------------------------
class OcvVideoCapture
{
public:
    OcvVideoCapture() : cap() {}

    virtual bool   __cdecl OpenFile(const char* filename, int apiPreference)
    {
        CV4D_TRY return cap.open(filename ? filename : "", apiPreference); CV4D_CATCH
        return false;
    }
    virtual bool   __cdecl OpenDevice(int index, int apiPreference)
    {
        CV4D_TRY return cap.open(index, apiPreference); CV4D_CATCH
        return false;
    }
    virtual bool   __cdecl IsOpened() { return cap.isOpened(); }
    virtual void   __cdecl Release()  { CV4D_TRY cap.release(); CV4D_CATCH }
    virtual bool   __cdecl Grab()     { CV4D_TRY return cap.grab(); CV4D_CATCH return false; }
    virtual bool   __cdecl Retrieve(OcvMat* image, int flag)
    {
        if (!image) return false;
        CV4D_TRY return cap.retrieve(M(image), flag); CV4D_CATCH
        return false;
    }
    virtual bool   __cdecl Read(OcvMat* image)
    {
        if (!image) return false;
        CV4D_TRY return cap.read(M(image)); CV4D_CATCH
        return false;
    }
    virtual bool   __cdecl SetProp(int propId, double value)
    {
        CV4D_TRY return cap.set(propId, value); CV4D_CATCH
        return false;
    }
    virtual double __cdecl GetProp(int propId)
    {
        CV4D_TRY return cap.get(propId); CV4D_CATCH
        return 0;
    }
    virtual const char* __cdecl GetBackendName()
    {
        static thread_local std::string name;
        CV4D_TRY name = cap.getBackendName(); CV4D_CATCH name.clear();
        return name.c_str();
    }

    cv::VideoCapture& Native() { return cap; }
    void __cdecl DestroySelf() { delete this; }

private:
    cv::VideoCapture cap;
};

CV4D_API OcvVideoCapture* __cdecl CreateOcvVideoCapture()
{
    CV4D_TRY return new OcvVideoCapture(); CV4D_CATCH
    return nullptr;
}

CV4D_API OcvVideoCapture* __cdecl CreateOcvVideoCaptureFile(const char* filename, int apiPreference)
{
    CV4D_TRY
        OcvVideoCapture* p = new OcvVideoCapture();
        p->OpenFile(filename, apiPreference);
        return p;
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvVideoCapture* __cdecl CreateOcvVideoCaptureDevice(int index, int apiPreference)
{
    CV4D_TRY
        OcvVideoCapture* p = new OcvVideoCapture();
        p->OpenDevice(index, apiPreference);
        return p;
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvVideoCapture(OcvVideoCapture* p)
{
    if (p) p->DestroySelf();
}

//------------------------------------------------------------------------------
// OcvVideoWriter : cv::VideoWriter
//------------------------------------------------------------------------------
class OcvVideoWriter
{
public:
    OcvVideoWriter() : w() {}

    virtual bool __cdecl OpenFile(const char* filename, int fourcc, double fps,
                                  int frameW, int frameH, bool isColor)
    {
        CV4D_TRY
            return w.open(filename ? filename : "", fourcc, fps, cv::Size(frameW, frameH), isColor);
        CV4D_CATCH
        return false;
    }
    virtual bool __cdecl OpenFileEx(const char* filename, int apiPreference, int fourcc, double fps,
                                    int frameW, int frameH, bool isColor)
    {
        CV4D_TRY
            return w.open(filename ? filename : "", apiPreference, fourcc, fps,
                          cv::Size(frameW, frameH), isColor);
        CV4D_CATCH
        return false;
    }
    virtual bool __cdecl IsOpened() { return w.isOpened(); }
    virtual void __cdecl Release()  { CV4D_TRY w.release(); CV4D_CATCH }
    virtual void __cdecl Write(OcvMat* image)
    {
        if (!image) return;
        CV4D_TRY w.write(M(image)); CV4D_CATCH
    }
    virtual bool __cdecl Set(int propId, double value)
    {
        CV4D_TRY return w.set(propId, value); CV4D_CATCH
        return false;
    }
    virtual double __cdecl GetProp(int propId)
    {
        CV4D_TRY return w.get(propId); CV4D_CATCH
        return 0;
    }
    virtual const char* __cdecl GetBackendName()
    {
        static thread_local std::string name;
        CV4D_TRY name = w.getBackendName(); CV4D_CATCH name.clear();
        return name.c_str();
    }

    void __cdecl DestroySelf() { delete this; }

private:
    cv::VideoWriter w;
};

CV4D_API OcvVideoWriter* __cdecl CreateOcvVideoWriter()
{
    CV4D_TRY return new OcvVideoWriter(); CV4D_CATCH
    return nullptr;
}

CV4D_API OcvVideoWriter* __cdecl CreateOcvVideoWriterFile(const char* filename, int fourcc, double fps,
                                                          int frameW, int frameH, int isColor)
{
    CV4D_TRY
        OcvVideoWriter* p = new OcvVideoWriter();
        p->OpenFile(filename, fourcc, fps, frameW, frameH, isColor != 0);
        return p;
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvVideoWriter(OcvVideoWriter* p)
{
    if (p) p->DestroySelf();
}

//------------------------------------------------------------------------------
// 工具
//------------------------------------------------------------------------------
/// 由 4 个字符生成 fourcc，例如 VideoWriter_Fourcc('X','V','I','D')

//==============================================================================
//  OcvVideoIO : Videoio 模块的纯函数集合
//    Delphi 端 OcvVideoIO 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvVideoIO
{
public:
    virtual int __cdecl FourCC(char c1, char c2, char c3, char c4)
    {
        return cv::VideoWriter::fourcc(c1, c2, c3, c4);
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvVideoIO* __cdecl CreateOcvVideoIO()
{
    static OcvVideoIO* inst = new OcvVideoIO();
    return inst;
}

// OcvVideoIO 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvVideoIO(OcvVideoIO* p)
{
    (void)p;
}
