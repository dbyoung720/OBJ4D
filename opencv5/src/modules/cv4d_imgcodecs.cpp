//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_imgcodecs.cpp   (模块: imgcodecs 图像编解码)
//  内容: imread / imwrite / imdecode / imencode / 多页读取
//  说明: 文件路径统一使用 UTF-8 编码（Delphi 侧用 cv4d_UTF8() 转换）
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/imgcodecs.hpp>

using namespace cv4d;

// params: 成对的 (参数ID, 值)，例如 IMWRITE_JPEG_QUALITY, 95

// buf: 文件字节流（如 TMemoryStream 内容）

// ext: 例如 ".png" / ".jpg"

/// 释放 ImgCodecs_ImEncode 分配的内存

/// 读取多页图像（如多页 TIFF）

//==============================================================================
//  OcvImgCodecs : ImgCodecs 模块的纯函数集合
//    Delphi 端 OcvImgCodecs 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvImgCodecs
{
public:
    virtual int __cdecl ImRead(const char* filename, OcvMat* dst, int flags)
    {
        if (!filename || !dst) return 0;
        CV4D_TRY
            cv::Mat m = cv::imread(filename, flags);
            M(dst) = m;
            return m.empty() ? 0 : 1;
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl ImWrite(const char* filename, OcvMat* img)
    {
        if (!filename || !img) return 0;
        CV4D_TRY return cv::imwrite(filename, M(img)) ? 1 : 0; CV4D_CATCH
        return 0;
    }
    virtual int __cdecl ImWriteEx(const char* filename, OcvMat* img, const int* params, int paramCount)
    {
        if (!filename || !img) return 0;
        CV4D_TRY
            std::vector<int> p;
            for (int i = 0; i + 1 < paramCount; i += 2) { p.push_back(params[i]); p.push_back(params[i + 1]); }
            return cv::imwrite(filename, M(img), p) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl ImDecode(const unsigned char* buf, int size, OcvMat* dst, int flags)
    {
        if (!buf || size <= 0 || !dst) return 0;
        CV4D_TRY
            cv::Mat raw(1, size, CV_8UC1, (void*)buf);
            cv::Mat m = cv::imdecode(raw, flags);
            M(dst) = m;
            return m.empty() ? 0 : 1;
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl ImEncode(const char* ext, OcvMat* img, unsigned char** outBuf,
                                        size_t* outSize, const int* params, int paramCount
    )
    {
        if (!ext || !img || !outBuf || !outSize) return 0;
        CV4D_TRY
            std::vector<int> p;
            for (int i = 0; i + 1 < paramCount; i += 2) { p.push_back(params[i]); p.push_back(params[i + 1]); }
            std::vector<unsigned char> buf;
            bool ok = cv::imencode(ext, M(img), buf, p);
            if (!ok) return 0;
            unsigned char* mem = (unsigned char*)::malloc(buf.size());
            if (!mem) return 0;
            if (!buf.empty()) std::memcpy(mem, buf.data(), buf.size());
            *outBuf = mem;
            *outSize = buf.size();
            return 1;
        CV4D_CATCH
        return 0;
    }
    virtual void __cdecl FreeBuffer(void* p)
    {
        if (p) ::free(p);
    }
    virtual int __cdecl ImReadMulti(const char* filename, OcvMatVector* mats, int flags)
    {
        if (!filename || !mats) return 0;
        CV4D_TRY
            std::vector<cv::Mat> v;
            bool ok = cv::imreadmulti(filename, v, flags);
            if (!ok) return 0;
            for (size_t i = 0; i < mats->v.size(); ++i) delete mats->v[i];
            mats->v.clear();
            for (size_t i = 0; i < v.size(); ++i) mats->v.push_back(new OcvMat(v[i]));
            return (int)v.size();
        CV4D_CATCH
        return 0;
    }
    virtual int __cdecl ImCount(const char* filename, int flags)
    {
        if (!filename) return 0;
        CV4D_TRY return (int)cv::imcount(filename, flags); CV4D_CATCH
        return 0;
    }
    virtual int __cdecl HaveImageReader(const char* filename)
    {
        if (!filename) return 0;
        CV4D_TRY return cv::haveImageReader(filename) ? 1 : 0; CV4D_CATCH
        return 0;
    }
    virtual int __cdecl HaveImageWriter(const char* filename)
    {
        if (!filename) return 0;
        CV4D_TRY return cv::haveImageWriter(filename) ? 1 : 0; CV4D_CATCH
        return 0;
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvImgCodecs* __cdecl CreateOcvImgCodecs()
{
    static OcvImgCodecs* inst = new OcvImgCodecs();
    return inst;
}

// OcvImgCodecs 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvImgCodecs(OcvImgCodecs* p)
{
    (void)p;
}
